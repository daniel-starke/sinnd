---
name: AlphaFold 2
aliases: [AlphaFold2, AlphaFold, AF2]
authors: [John Jumper, Richard Evans, Alexander Pritzel, Tim Green, Michael Figurnov, et al.]
organization: [DeepMind, Seoul National University]
published: 2021-07-15
venue: Nature 2021
field: science
tags: [protein-structure-prediction, protein-folding, multiple-sequence-alignment, evoformer, triangular-attention, invariant-point-attention, equivariant-transformer, attention, scientific-machine-learning, structural-biology]
parameters:
  AlphaFold 2 (sheet block, 4 extra-MSA and 48 Evoformer blocks): 92.7M
license: Apache-2.0 (code), CC BY 4.0 (parameters)
sinnd: simplified
---

# AlphaFold 2

AlphaFold 2 is an end-to-end neural network that predicts a protein's three-dimensional structure
from its amino acid sequence and multiple sequence alignments. It couples an Evoformer trunk over
MSA and residue-pair representations with an equivariant structure module that iteratively updates
residue frames, reaching near-experimental accuracy in CASP14.

## Purpose and applications

Experimental structure determination (X-ray crystallography, cryo-EM and NMR) has solved structures
for only about 100,000 unique proteins, a tiny fraction of the billions of known sequences. Earlier
structure predictors fell far short of atomic accuracy when no close homologue was available.
AlphaFold 2 was built to close that gap by learning evolutionary and geometric constraints directly
from MSAs and known PDB structures. It was validated blindly in CASP14 (May-July 2020, entered as
`AlphaFold2`) and later released with open code and weights. Its applications include protein
function annotation, molecular replacement and cryo-EM interpretation, mutational and variant
analysis, drug discovery, and large-scale structure databases such as the AlphaFold Protein
Structure Database and the human proteome predictions. AlphaFold-Multimer extends the family to
protein complexes, and AlphaFold 3 extends it to nucleic acids, ligands and other molecules.

## Key innovations

- **Evoformer trunk:** each block updates the `[S, N, c_m]` MSA representation and the
  `[N, N, c_z]` pair representation together. Gated row-wise MSA attention is biased by the pair
  representation, column-wise attention exchanges information between sequences, and a transition
  MLP updates each MSA row. The pair representation is refined by an outer product mean of the MSA
  and by triangle multiplicative updates and triangle attention over the residue-residue graph.
  This lets information move between "same residue in different sequences" and "pair of residues"
  axes throughout the network.
- **Triangle updates on the pair graph:** outgoing and incoming triangle multiplication
  (`sum_k a_ik c ∘ b_jk c` and `sum_k a_kj c ∘ b_ki c`) let each edge combine two edges that share
  an endpoint with a third; triangle attention applies gated attention over edges around the
  starting or ending node. Both are cheap compared with dense attention over all pairs and encode
  the geometry of residue triangles.
- **Invariant Point Attention (IPA):** the structure module represents every residue by a rigid
  frame `(R_i, t_i)` and updates it through attention that combines scalar features, 3D point
  features transformed into the global frame and back, and pair features. Scalar and point terms
  are invariant under global rigid motions, so the attention and the predicted frame updates are
  equivariant; each layer refines the backbone frames directly instead of predicting coordinates
  from a fixed template.
- **End-to-end frames and FAPE:** the network predicts a 6-DOF backbone update per residue
  (a normalized quaternion and a translation) and composes it with the current frame. The Frame
  Aligned Point Error (FAPE) loss compares predicted and true atom positions in local residue
  frames with a clamp, coupling global structure to local geometry; auxiliary losses train the
  distogram, masked MSA, pLDDT and other heads jointly.
- **Iterative refinement and self-distillation:** recycling feeds the structure-module output back
  into the trunk three times, and the structure module itself applies the same eight-layer
  weight-shared iteration. A model trained only on the PDB predicts structures for 355,993
  diverse Uniclust30 sequences; these noisy self-distillation examples make up 75% of training
  examples and improve accuracy without new experimental labels. The per-residue pLDDT head
  gives a calibrated confidence score alongside the coordinates.

## Architecture

Reference variant: the monomer CASP14 model with 48 Evoformer blocks, MSA channel 256, pair
channel 128, single channel 384, 65 relative-position bins, and a structure module with 8 shared
layers, 12 attention heads, scalar query/key/value sizes 16/16/16, point query/key/value sizes
4/8 and `position_scale = 10.0`. Templates are used only by the released models 1 and 2; models 3 to 5 run without them, which
is the variant the SiNND block below follows: input embedder, extra MSA stack, Evoformer trunk and
the frame-based structure module with the pLDDT head. Recycling with three iterations, the all-atom
side-chain module, the distogram head and the confidence and pTM heads are left out.

The inputs are `target_feat [N, 22]` (a domain-break flag and the 21-way one-hot amino acid
code), `msa_feat [S, N,
49]` (one-hot residue and MSA profile features), `extra_msa_feat [E, N, 25]` (one-hot residue, gap
and mask plus the two deletion features of the unclustered MSA rows), integer `residue_index [N]`,
and the sequence and MSA masks. The input embedder adds a linear projection of the target features as row 0 of the
linearly projected MSA features, and forms the pair representation from a left and right linear
projection of the target features plus a learned projection of the one-hot clipped relative
position `residue_index[i] - residue_index[j]` in 65 bins (`[-32, 32]`).

Each Evoformer block (Algorithm 6) applies, in order: gated row-wise MSA attention with a pair
bias (Alg. 7), gated column-wise MSA attention (Alg. 8), a pre-norm two-layer MSA transition
(Alg. 9), a masked outer product mean (Alg. 10), outgoing and incoming gated triangle
multiplication (Alg. 11-12), starting- and ending-node triangle attention (Alg. 13-14), and a
pre-norm two-layer pair transition (Alg. 15). The outer product mean is computed after the MSA
transition, which is the official monomer setting (`outer_product_mean.first = False`). Masks are
applied to the projected features and attention logits; the square pair mask is
`seq_mask[i] * seq_mask[j]`.

The extra MSA stack (Algorithm 18) runs four blocks of the same shape over a second, much
deeper MSA of unclustered rows, projected to 64 channels. Its only task is to refine the pair
representation, and it replaces the column-wise attention by global column attention
(Algorithm 19): one query per residue, formed as the masked mean over the sequences, attends to all
sequences with keys and values that are shared by the heads.

The single representation is the first MSA row after a linear projection to 384 channels. The
structure module normalizes the single and pair representations once, initializes every residue
frame to identity, and applies the same eight `FoldIteration` layers: IPA (Alg. 22), a residual
layer norm, a three-linear transition with ReLU and a residual, a linear backbone update to six
values, quaternion normalization and conversion to a rotation matrix, and frame composition
(Alg. 23). The predicted Cα position is the final frame translation multiplied by
`position_scale = 10`. A layer-normed two-layer ReLU MLP with 50 output bins predicts pLDDT; the
mean of the softmax bin centers `(i + 0.5) / 50` multiplied by 100 gives a scalar in `[0, 100]`.

| Stage | Operation | Output shape |
|---|---|---|
| Input | `target_feat`, `msa_feat`, `extra_msa_feat`, `residue_index`, `seq_mask`, `msa_mask`, `extra_msa_mask` | `[N, 22]`, `[S, N, 49]`, `[E, N, 25]`, `[N]`, `[N]`, `[S, N]`, `[E, N]` |
| Input embedder | target + MSA linear projections; left + right target projections + 65-bin relative position lookup | `msa [S, N, 256]`, `pair [N, N, 128]` |
| Extra MSA stack ×4 | linear `25 -> 64`; row MSA attention + pair bias; global column attention; MSA transition `64 -> 256 -> 64`; the same pair updates | `extra [E, N, 64]`, `pair [N, N, 128]` |
| Evoformer block ×48 | row MSA attention + pair bias; column MSA attention; MSA transition `256 -> 1024 -> 256`; outer product mean to `128`; outgoing and incoming triangle multiplication (`128` intermediate); starting and ending triangle attention (4 heads); pair transition `128 -> 512 -> 128` | `msa [S, N, 256]`, `pair [N, N, 128]` |
| Single representation | first MSA row linear `256 -> 384` | `[N, 384]` |
| Structure module ×8 shared | layer norm, linear `384 -> 384`, pair layer norm; IPA (12 heads, scalar q/k/v 16, point q/k/v 4/8); residual transition `384 -> 384` ×3; backbone update `384 -> 6`; quaternion to rotation and frame composition | `rot [N, 3, 3]`, `trans [N, 3]` |
| Cα output | final translation times `position_scale = 10` | `[N, 3]` |
| pLDDT head | layer norm, linear `384 -> 128`, ReLU, linear `128 -> 128`, ReLU, linear `128 -> 50`, softmax and bin-center expectation ×100 | `[N]` |

The SiNND block has 92,702,032 parameters: 48 separate Evoformer blocks of 1,829,952 parameters
each (87,837,696 total), four extra-MSA blocks of 701,312 each (2,805,248), 33,024 in the input
embedder, 1,664 in the extra MSA projection, 98,688 in the single projection and 1,925,712 in the
shared structure module and pLDDT head. Every one of these numbers equals the corresponding
modules of the released `params_model_5.npz` (92,899,674 parameters in total); the difference of
197,642 is the side-chain module (166,414), the distogram (8,256), masked-MSA (5,911) and
experimentally-resolved (14,245) heads and the three recycling projections (2,816), none of which
the block contains. Models 1 and 2 hold the template stacks on top.

## Features

- **Inputs:** protein sequence-derived target features, a multiple sequence alignment and residue
  masks; optional templates in the full model (left out of the SiNND block); integer residue
  indices for relative positions. The full prediction pipeline searches UniRef90, BFD, Uniclust30
  and MGnify for MSAs and PDB70/PDB for templates.
- **Resolution and size:** residues are represented individually (no fixed crop at inference);
  the pair representation grows as `N²` and the MSA as `S N`, so memory and time grow with protein
  length and MSA depth. The paper's timings go up to a 2,500-residue chain, which needs more memory than one V100 has;
Fig. 1d shows a prediction for a 2,180-residue protein.
- **Outputs:** the full model predicts all heavy-atom coordinates, side-chain torsion angles, a
  binned distogram and per-residue pLDDT; pTM models add predicted TM-score and predicted aligned
  error. The SiNND block outputs Cα coordinates `[N, 3]` and pLDDT `[N]`.
- **Equivariance and frames:** the structure module operates on rigid frames and IPA combines
  scalar, point and pair features in a rotation-equivariant way; no explicit rotation
  augmentation is needed, and frames are updated by quaternion composition.
- **Confidence:** pLDDT is a per-residue expected local lDDT-Cα score in `[0, 100]`; the paper
  shows it tracks lDDT-Cα and is used to rank the five model predictions.
- **Checkpoints and licensing:** official v2.3 releases provide 5 CASP14 models, 5 pTM models and
  5 AlphaFold-Multimer models. Code is Apache-2.0; parameters are CC BY 4.0. The AlphaFold
  Protein Structure Database distributes predicted structures under CC BY 4.0.
- **Inference:** no batch normalization or dropout at inference; the structure module is
  weight-shared across its eight iterations, while the 48 Evoformer blocks have separate weights.

## Compute and data

- **Training data:** a PDB copy downloaded on 28 August 2019, with structures filtered to a
  release cutoff of 30 April 2018, plus a self-distillation set of 355,993 sequences from
  Uniclust30 (v2018_08), whose predicted structures were filtered to a high-confidence subset.
  Each training example comes from the self-distillation set with 75% probability and from the
  PDB with 25% probability. Chains are randomly cropped to 256 residues during initial training and
  384 during fine-tuning; MSAs are subsampled and augmented (block deletion, clustering,
  extra-MSA sampling).
- **Training cost:** 128 TPU v3 cores, one sequence per core (batch size 128), around 10 million
  samples until convergence; about one week of initial training and four additional days of
  fine-tuning. The paper trains five models with different random seeds, some with templates and
  some without.
- **Results:** on the 87 CASP14 domains, AlphaFold had median backbone accuracy 0.96 Å
  Cα r.m.s.d.95 (95% confidence interval 0.85-1.16 Å), against 2.8 Å (2.7-4.0 Å) for the next
  best method; median all-atom accuracy was 1.5 Å r.m.s.d.95 (1.2-1.6 Å), against 3.5 Å
  (3.1-4.2 Å). On 3,144 recent PDB chains with no training template above 40% identity, the
  median full-chain Cα r.m.s.d.95 was 1.46 Å (1.40-1.56 Å).
- **Inference cost:** with the open-source code on one V100 GPU and a single model, the paper
  reports 4.8 minutes for 256 residues, 9.2 minutes for 384 residues and 18 hours for 2,500
  residues with MSA ensembling as in CASP14. Ensembling is off for most inference, which is eight
  times faster: 0.6 minutes, 1.1 minutes and 2.1 hours. A 16 GB V100 holds about 1,300 residues.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| AlphaFold 2 | 2021 | Monomer model described here: 48 Evoformer blocks, 8 shared structure-module layers, template and extra-MSA stacks, recycling and all-atom side chains; CASP14 production used five models | — |
| AlphaFold-Multimer | 2021-2022 | Extends the same trunk and structure module to protein complexes with multimer training data and pair features; v2.3 updates the multimer weights | — |
| AlphaFold 3 | 2024 | Replaces the Evoformer and structure module with a token-level Pairformer and a diffusion module; predicts complexes with proteins, nucleic acids, ions, ligands and modified residues | [alphafold-3](alphafold-3.md) |
| RoseTTAFold | 2021 | Three-track network coupling 1D sequence, 2D distance and 3D coordinate tracks with iterative refinement, written after CASP14 along the lines of AlphaFold 2 and close to it in accuracy | — |
| ColabFold | 2022 | Fast MMseqs2-based MSA generation and batched AlphaFold 2 inference in a Colab-friendly pipeline | — |
| OpenFold | 2024 | Open-source PyTorch reimplementation of AlphaFold 2 trained from scratch, with memory-efficient attention and custom kernels | — |
| ESMFold | 2022 | Uses a protein language model (ESM-2) as the sequence encoder, allowing single-sequence folding without an MSA search | — |

## Lineage

- **Predecessors:** AlphaFold (CASP13, 2018), a contact-map CNN followed by gradient-based
  structure optimization; co-evolution-based contact predictors (DNCON2, RaptorX-Contact) and
  template-based homology modeling (MODELLER, SWISS-MODEL, Rosetta).
- **Successors:** AlphaFold-Multimer for complexes; [AlphaFold 3](alphafold-3.md) for all-atom
  complexes with nucleic acids and ligands; OpenFold and ColabFold as open-source and accessible reimplementations;
  ESMFold as a language-model-based single-sequence alternative; AlphaFold Protein Structure
  Database for proteome-scale predictions; RFdiffusion and related design methods built on residue
  frame representations.

## Strengths and weaknesses

### Strengths

- Near-experimental accuracy on blind assessment: median backbone 0.96 Å Cα r.m.s.d.95 and
  all-atom 1.5 Å r.m.s.d.95 on CASP14, far ahead of the 2.8 Å and 3.5 Å of the best alternatives,
  including novel folds without templates.
- Accurate side chains when the backbone is accurate, and a calibrated per-residue pLDDT
  confidence score that correlates with lDDT-Cα and supports model ranking.
- End-to-end differentiable frame prediction with an equivariant attention mechanism that
  directly encodes 3D geometry and avoids explicit all-pair distance prediction.
- Strong coverage of proteome-scale work: predicts a 384-residue protein in minutes on a single
  GPU; open code (Apache-2.0) and weights (CC BY 4.0); five-model ensembles and pTM/multimer
  weights are maintained.

### Weaknesses

- Depends on a deep, well-aligned multiple sequence alignment; accuracy drops sharply for
  proteins with few homologues, orphan sequences or highly divergent families.
- Outputs a single static conformation per sequence and does not model conformational ensembles,
  dynamics or alternative states; pLDDT identifies disordered or uncertain regions but does not
  predict their conformations.
- The monomer model does not predict protein complexes (AlphaFold-Multimer is separate) or
  nucleic acids, ligands and ions (AlphaFold 3 is separate); all-atom predictions may need
  constrained relaxation to remove clashes.
- Cost grows with `N²` pair storage and MSA depth; long chains (thousands of residues) take hours,
  and the full inference pipeline requires large genetic databases and template searches.
- Training requires a large TPU cluster and a self-distillation set; the official weights and
  databases have separate licenses (CC BY 4.0 parameters, share-alike genetic databases), and the simplified SiNND block leaves out templates, recycling, all-atom side chains and most
  training heads.

## SiNND

```sinnd
import std.nn

layer RelativePosition(@dtype(:int64) residue_index: [N]; bins: int = 65, dim: int = 128)
    -> (y: [N, N, dim]) {
    """
    Algorithm 4: clipped relative residue distance `residue_index[i] - residue_index[j]` in the 65
    bins `[-32, 32]`, one-hot projected to `dim` (plus a bias).
    """
    param weight: [bins, dim]
    param bias: [dim]
    offset = Unsqueeze(residue_index, axis=1) .- Unsqueeze(residue_index, axis=0)
    index = min(max(offset .+ bins ÷ 2, 0), bins - 1)
    y = Gather(weight, index) .+ bias
}

layer InputEmbedder(target_feat: [N, target_dim], msa_feat: [S, N, msa_dim],
                    @dtype(:int64) residue_index: [N];
                    target_dim: int = 22, msa_dim: int = 49, msa_channel: int = 256,
                    pair_channel: int = 128)
    -> (msa: [S, N, msa_channel], pair: [N, N, pair_channel]) {
    """Algorithm 3: target and MSA features to the initial MSA and pair representations."""
    target_1d = Linear(target_feat, out=msa_channel)
    msa_out = Unsqueeze(target_1d, axis=0) .+ Linear(msa_feat, out=msa_channel)
    left = Linear(target_feat, out=pair_channel)
    right = Linear(target_feat, out=pair_channel)
    pair_out = Unsqueeze(left, axis=1) .+ Unsqueeze(right, axis=0) .+
        RelativePosition(residue_index; dim=pair_channel)
    msa = msa_out
    pair = pair_out
}

layer Transition(x: [B..., C]; factor: int = 4) -> (y: [B..., C]) {
    """Algorithms 9 and 15: pre-norm two-layer MLP with `factor * C` hidden units."""
    y = Linear(ReLU(Linear(LayerNorm(x), out=factor * C)), out=C)
}

layer OuterProductMean(msa: [S, N, C], mask: [S, N]; mid: int = 32, out: int = 128)
    -> (y: [N, N, out]) {
    """Algorithm 10: masked mean outer product of two projections of the MSA."""
    h = LayerNorm(msa)
    ml = Unsqueeze(mask, axis=-1) .* Linear(h, out=mid)
    mr = Unsqueeze(mask, axis=-1) .* Linear(h, out=mid)
    left = Rearrange(ml, [S, N, mid], [(mid, N), S])
    right = Rearrange(mr, [S, N, mid], [S, (mid, N)])
    prod = left * right
    let C1 = mid
    let C2 = mid
    cube = Reshape(prod, [C1, N, C2, N])
    flat = Rearrange(cube, [C1, I, C2, J], [I, J, (C1, C2)])
    norm = Transpose(mask) * mask
    y = Linear(flat; out) ./ (Unsqueeze(norm, axis=-1) .+ 1e-3)
}

layer TriangleMultiplication(z: [N, N, C], mask: [N, N]; mid: int = 128,
                             incoming: bool = false) -> (y: [N, N, C]) {
    """Algorithms 11 and 12: gated triangle multiplication (outgoing or incoming)."""
    x = LayerNorm(z)
    m = Unsqueeze(mask, axis=-1)
    left = m .* Linear(x, out=mid) .* Sigmoid(Linear(x, out=mid))
    right = m .* Linear(x, out=mid) .* Sigmoid(Linear(x, out=mid))
    if incoming {
        l = Rearrange(left, [K1, J1, mid], [mid, J1, K1])
        r = Rearrange(right, [K1, I1, mid], [mid, K1, I1])
        p = l * r
        c = Rearrange(p, [mid, J1, I1], [I1, J1, mid])
    } else {
        l = Rearrange(left, [I2, K2, mid], [mid, I2, K2])
        r = Rearrange(right, [J2, K2, mid], [mid, K2, J2])
        p = l * r
        c = Rearrange(p, [mid, I2, J2], [I2, J2, mid])
    }
    y = Linear(LayerNorm(c), out=C) .* Sigmoid(Linear(x, out=C))
}

layer TriangleAttentionCore(z: [N, N, C], mask: [N, N]; heads: int = 4)
    -> (y: [N, N, C]) {
    """Algorithm 13: gated attention over the edges around the starting node."""
    let d = C / heads
    x = LayerNorm(z)
    q = Rearrange(Linear(x, out=C, use_bias=false), [I, J, (heads, d)],
                  [heads, I, J, d])
    k = Rearrange(Linear(x, out=C, use_bias=false), [I, J, (heads, d)],
                  [heads, I, J, d])
    v = Rearrange(Linear(x, out=C, use_bias=false), [I, J, (heads, d)],
                  [heads, I, J, d])
    bias = Rearrange(Linear(x, out=heads, use_bias=false), [I, J, heads],
                     [heads, I, J])
    gate = Rearrange(Sigmoid(Linear(x, out=C)), [I, J, (heads, d)],
                     [heads, I, J, d])
    scores = (q * k') * (1 / sqrt(d)) .+ Unsqueeze(bias, axis=1)
    valid = Unsqueeze(Unsqueeze(mask, axis=1), axis=0) .> 0.5
    attn = Softmax(Where(valid, scores, -1e9), axis=-1)
    o = (attn * v) .* gate
    y = Linear(Rearrange(o, [heads, I, J, d], [I, J, (heads, d)]), out=C)
}

layer TriangleAttention(z: [N, N, C], mask: [N, N]; heads: int = 4,
                        starting: bool = true) -> (y: [N, N, C]) {
    """Algorithms 13 and 14: triangle attention around the starting or ending node."""
    if starting {
        y = TriangleAttentionCore(z, mask; heads)
    } else {
        zt = Rearrange(z, [I, J, C], [J, I, C])
        mt = Rearrange(mask, [I, J], [J, I])
        yt = TriangleAttentionCore(zt, mt; heads)
        y = Rearrange(yt, [J, I, C], [I, J, C])
    }
}

layer MSARowAttention(msa: [S, N, C], pair: [N, N, Z], msa_mask: [S, N];
                      heads: int = 8) -> (y: [S, N, C]) {
    """Algorithm 7: gated row-wise MSA attention with a pair bias."""
    let d = C / heads
    x = LayerNorm(msa)
    p = LayerNorm(pair)
    q = Rearrange(Linear(x, out=C, use_bias=false), [S, N, (heads, d)],
                  [heads, S, N, d])
    k = Rearrange(Linear(x, out=C, use_bias=false), [S, N, (heads, d)],
                  [heads, S, N, d])
    v = Rearrange(Linear(x, out=C, use_bias=false), [S, N, (heads, d)],
                  [heads, S, N, d])
    bias = Rearrange(Linear(p, out=heads, use_bias=false), [I, J, heads],
                     [heads, I, J])
    gate = Rearrange(Sigmoid(Linear(x, out=C)), [S, N, (heads, d)],
                     [heads, S, N, d])
    scores = (q * k') * (1 / sqrt(d)) .+ Unsqueeze(bias, axis=1)
    valid = Unsqueeze(Unsqueeze(msa_mask, axis=1), axis=0) .> 0.5
    attn = Softmax(Where(valid, scores, -1e9), axis=-1)
    y = Linear(Rearrange((attn * v) .* gate, [heads, S, N, d], [S, N, (heads, d)]),
               out=C)
}

layer MSAColumnAttention(msa: [S, N, C], msa_mask: [S, N]; heads: int = 8)
    -> (y: [S, N, C]) {
    """Algorithm 8: gated column-wise MSA attention over the sequences."""
    let d = C / heads
    mt = Rearrange(msa, [S, N, C], [N, S, C])
    mm = Rearrange(msa_mask, [S, N], [N, S])
    x = LayerNorm(mt)
    q = Rearrange(Linear(x, out=C, use_bias=false), [N, S, (heads, d)],
                  [heads, N, S, d])
    k = Rearrange(Linear(x, out=C, use_bias=false), [N, S, (heads, d)],
                  [heads, N, S, d])
    v = Rearrange(Linear(x, out=C, use_bias=false), [N, S, (heads, d)],
                  [heads, N, S, d])
    gate = Rearrange(Sigmoid(Linear(x, out=C)), [N, S, (heads, d)],
                     [heads, N, S, d])
    scores = (q * k') * (1 / sqrt(d))
    valid = Unsqueeze(Unsqueeze(mm, axis=1), axis=0) .> 0.5
    attn = Softmax(Where(valid, scores, -1e9), axis=-1)
    o = Linear(Rearrange((attn * v) .* gate, [heads, N, S, d], [N, S, (heads, d)]),
               out=C)
    y = Rearrange(o, [N, S, C], [S, N, C])
}

layer MSAColumnGlobalAttention(msa: [S, N, C], msa_mask: [S, N]; heads: int = 8)
    -> (y: [S, N, C]) {
    """
    Algorithm 19: column-wise global attention of the extra MSA stack. One query per residue,
    the mean over the sequences, attends to all sequences with shared keys and values.
    """
    let d = C / heads
    x = LayerNorm(Rearrange(msa, [S, N, C], [N, S, C]))
    m = Unsqueeze(Rearrange(msa_mask, [S, N], [N, S]), axis=-1)
    avg = Sum(m .* x, axes=1) ./ (Sum(m, axes=1) .+ 1e-10)
    q = Rearrange(Linear(avg, out=C, use_bias=false), [N, (heads, d)], [N, heads, d]) *
        (1 / sqrt(d))
    k = Linear(x, out=d, use_bias=false)
    v = Linear(x, out=d, use_bias=false)
    gate = Rearrange(Sigmoid(Linear(x, out=C)), [N, S, (heads, d)], [N, S, heads, d])
    valid = Unsqueeze(Rearrange(msa_mask, [S, N], [N, S]), axis=1) .> 0.5
    attn = Softmax(Where(valid, q * k', -1e9), axis=-1)
    o = Unsqueeze(attn * v, axis=1) .* gate
    y = Rearrange(Linear(Rearrange(o, [N, S, heads, d], [N, S, (heads, d)]), out=C),
                  [N, S, C], [S, N, C])
}

layer EvoformerBlock(msa: [S, N, msa_channel], pair: [N, N, pair_channel],
                     msa_mask: [S, N], pair_mask: [N, N];
                     msa_channel: int = 256, pair_channel: int = 128,
                     msa_heads: int = 8, triangle_heads: int = 4, outer: int = 32,
                     mid: int = 128, global_column: bool = false)
    -> (msa_out: [S, N, msa_channel], pair_out: [N, N, pair_channel]) {
    """
    Algorithm 6 lines 2-10: one Evoformer block with separate weights per block. The extra MSA
    stack (Algorithm 18) is the same block with global column attention.
    """
    msa = msa .+ MSARowAttention(msa, pair, msa_mask; heads=msa_heads)
    if global_column {
        msa = msa .+ MSAColumnGlobalAttention(msa, msa_mask; heads=msa_heads)
    } else {
        msa = msa .+ MSAColumnAttention(msa, msa_mask; heads=msa_heads)
    }
    msa = msa .+ Transition(msa; factor=4)
    pair = pair .+ OuterProductMean(msa, msa_mask; mid=outer, out=pair_channel)
    pair = pair .+ TriangleMultiplication(pair, pair_mask; mid, incoming=false)
    pair = pair .+ TriangleMultiplication(pair, pair_mask; mid, incoming=true)
    pair = pair .+ TriangleAttention(pair, pair_mask; heads=triangle_heads, starting=true)
    pair = pair .+ TriangleAttention(pair, pair_mask; heads=triangle_heads, starting=false)
    pair = pair .+ Transition(pair; factor=4)
    msa_out = msa
    pair_out = pair
}

layer PointsToGlobal(points: [N, heads, P, 3], rot: [N, 3, 3], trans: [N, 3])
    -> (y: [N, heads, P, 3]) {
    """Rigid transform `R p + t` of row-vector points."""
    let c = 3
    flat = Rearrange(points, [N, heads, P, c], [N, (heads, P), c])
    g = flat * rot' .+ Unsqueeze(trans, axis=1)
    y = Rearrange(g, [N, (heads, P), c], [N, heads, P, c])
}

layer PointsToLocal(points: [N, heads, P, 3], rot: [N, 3, 3], trans: [N, 3])
    -> (y: [N, heads, P, 3]) {
    """Inverse rigid transform `R' (p - t)` of row-vector points."""
    let c = 3
    flat = Rearrange(points, [N, heads, P, c], [N, (heads, P), c])
    l = (flat .- Unsqueeze(trans, axis=1)) * rot
    y = Rearrange(l, [N, (heads, P), c], [N, heads, P, c])
}

layer InvariantPointAttention(s: [N, seq_channel], z: [N, N, pair_channel],
                              seq_mask: [N], rot: [N, 3, 3], trans: [N, 3];
                              seq_channel: int = 384, pair_channel: int = 128,
                              heads: int = 12, scalar_qk: int = 16,
                              scalar_v: int = 16, point_qk: int = 4,
                              point_v: int = 8) -> (y: [N, seq_channel]) {
    """Algorithm 22: invariant point attention over scalar, point and pair features."""
    param head_weight: [heads]
    let coords = 3
    let q_len = heads * point_qk
    let kv_len = heads * (point_qk + point_v)
    q_scalar = Rearrange(Linear(s, out=heads * scalar_qk), [N, (heads, scalar_qk)],
                         [heads, N, scalar_qk])
    kv_scalar = Reshape(Linear(s, out=heads * (scalar_qk + scalar_v)),
                        [N, heads, scalar_qk + scalar_v])
    k_scalar = Rearrange(kv_scalar[:, :, 0:scalar_qk], [N, heads, scalar_qk],
                         [heads, N, scalar_qk])
    v_scalar = Rearrange(kv_scalar[:, :, scalar_qk:scalar_qk + scalar_v],
                         [N, heads, scalar_v], [heads, N, scalar_v])
    q_points = Linear(s, out=heads * 3 * point_qk)
    qx = Reshape(q_points[:, 0:q_len], [N, heads, point_qk])
    qy = Reshape(q_points[:, q_len:2 * q_len], [N, heads, point_qk])
    qz = Reshape(q_points[:, 2 * q_len:3 * q_len], [N, heads, point_qk])
    q_points = PointsToGlobal(Stack(qx, qy, qz, axis=-1), rot, trans)
    kv_points = Linear(s, out=heads * 3 * (point_qk + point_v))
    kx = Reshape(kv_points[:, 0:kv_len], [N, heads, point_qk + point_v])
    ky = Reshape(kv_points[:, kv_len:2 * kv_len], [N, heads, point_qk + point_v])
    kz = Reshape(kv_points[:, 2 * kv_len:3 * kv_len], [N, heads, point_qk + point_v])
    kv_points = PointsToGlobal(Stack(kx, ky, kz, axis=-1), rot, trans)
    k_points = kv_points[:, :, 0:point_qk, :]
    v_points = kv_points[:, :, point_qk:point_qk + point_v, :]
    scalar = (q_scalar * k_scalar') * (1 / sqrt(3.0 * scalar_qk))
    pair_bias = Rearrange(Linear(z, out=heads), [I, J, heads], [heads, I, J]) *
        sqrt(1.0 / 3.0)
    diff = Unsqueeze(q_points, axis=1) .- Unsqueeze(k_points, axis=0)
    point_dist = Rearrange(Sum(diff .* diff, axes=(3, 4)), [I, J, heads],
                           [heads, I, J])
    point_weight = Softplus(head_weight) * sqrt(1.0 / (3.0 * point_qk * 4.5)) * -0.5
    point_score = point_dist .* Unsqueeze(Unsqueeze(point_weight, axis=1), axis=2)
    logits = scalar .+ point_score .+ pair_bias
    pair_mask = Unsqueeze(seq_mask, axis=1) .* Unsqueeze(seq_mask, axis=0)
    logits = logits .- 1e5 * (1.0 - Unsqueeze(pair_mask, axis=0))
    attn = Softmax(logits, axis=-1)
    o_scalar = Rearrange(attn * v_scalar, [heads, N, scalar_v],
                         [N, (heads, scalar_v)])
    v_h = Rearrange(v_points, [N, heads, point_v, coords],
                    [heads, N, (point_v, coords)])
    o_points = Rearrange(attn * v_h, [heads, N, (point_v, coords)],
                         [N, heads, point_v, coords])
    o_points = PointsToLocal(o_points, rot, trans)
    local_flat = Rearrange(o_points, [N, heads, point_v, coords],
                           [N, (heads, point_v), coords])
    lx = local_flat[:, :, 0]
    ly = local_flat[:, :, 1]
    lz = local_flat[:, :, 2]
    norm = sqrt(lx .* lx .+ ly .* ly .+ lz .* lz .+ 1e-8)
    a_t = Rearrange(attn, [heads, I, J], [I, heads, J])
    o_pair = Rearrange(a_t * z, [I, heads, pair_channel],
                       [I, (heads, pair_channel)])
    y = Linear(Concat(o_scalar, lx, ly, lz, norm, o_pair, axis=-1),
               out=seq_channel)
}

layer FoldIteration(act: [N, seq_channel], pair: [N, N, pair_channel], seq_mask: [N],
                    rot: [N, 3, 3], trans: [N, 3];
                    seq_channel: int = 384, pair_channel: int = 128, heads: int = 12,
                    scalar_qk: int = 16, scalar_v: int = 16, point_qk: int = 4,
                    point_v: int = 8)
    -> (out_act: [N, seq_channel], out_rot: [N, 3, 3], out_trans: [N, 3]) {
    """Algorithm 20 lines 6-10: IPA, transition and backbone update of one layer."""
    attn = InvariantPointAttention(act, pair, seq_mask, rot, trans;
                                   seq_channel, pair_channel, heads, scalar_qk,
                                   scalar_v, point_qk, point_v)
    act = LayerNorm(act .+ attn)
    act = LayerNorm(act .+ Linear(ReLU(Linear(ReLU(Linear(act, out=seq_channel)),
                                              out=seq_channel)), out=seq_channel))
    update = Linear(act, out=6)
    b = update[:, 0]
    c = update[:, 1]
    d = update[:, 2]
    tx = update[:, 3]
    ty = update[:, 4]
    tz = update[:, 5]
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
    upd_rot = Stack(row0, row1, row2, axis=1)
    t_up = Stack(tx, ty, tz, axis=-1)
    t_global = Squeeze(rot * Unsqueeze(t_up, axis=-1), axis=-1)
    out_act = act
    out_rot = rot * upd_rot
    out_trans = trans .+ t_global
}

layer PredictedLDDT(act: [N, C]; hidden: int = 128, bins: int = 50) -> (plddt: [N]) {
    """Algorithm 29: per-residue pLDDT from the structure-module single representation."""
    h = LayerNorm(act)
    h = ReLU(Linear(h, out=hidden))
    h = ReLU(Linear(h, out=hidden))
    probs = Softmax(Linear(h, out=bins), axis=-1)
    let centers = for i in 0:bins {
        yield (i + 0.5) / bins
    }
    plddt = Sum(probs .* const(centers), axes=1) * 100.0
}

layer StructureModule(single: [N, seq_channel], pair: [N, N, pair_channel],
                      seq_mask: [N];
                      seq_channel: int = 384, pair_channel: int = 128, layers: int = 8,
                      heads: int = 12, scalar_qk: int = 16, scalar_v: int = 16,
                      point_qk: int = 4, point_v: int = 8,
                      position_scale: float = 10.0, lddt_hidden: int = 128,
                      lddt_bins: int = 50) -> (ca: [N, 3], plddt: [N]) {
    """Algorithm 20: shared structure-module layers update the frames from identity."""
    let fold = FoldIteration(; seq_channel, pair_channel, heads, scalar_qk, scalar_v,
                             point_qk, point_v)
    act = Linear(LayerNorm(single), out=seq_channel)
    pair_norm = LayerNorm(pair)
    rot = Expand(const(((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))),
                 [N, 3, 3])
    trans = zeros(shape=[N, 3])
    for i in 0:layers {
        (act, rot, trans) = fold(act, pair_norm, seq_mask, rot, trans)
    }
    ca = trans * position_scale
    plddt = PredictedLDDT(act; hidden=lddt_hidden, bins=lddt_bins)
}

model AlphaFold2(target_feat: [N, 22], msa_feat: [S, N, 49], extra_msa_feat: [E, N, 25],
                 @dtype(:int64) residue_index: [N], seq_mask: [N], msa_mask: [S, N],
                 extra_msa_mask: [E, N];
                 msa_channel: int = 256, pair_channel: int = 128,
                 extra_msa_channel: int = 64, extra_blocks: int = 4,
                 seq_channel: int = 384, blocks: int = 48, layers: int = 8,
                 msa_heads: int = 8, triangle_heads: int = 4, structure_heads: int = 12,
                 outer: int = 32, mid: int = 128, scalar_qk: int = 16,
                 scalar_v: int = 16, point_qk: int = 4, point_v: int = 8,
                 position_scale: float = 10.0, lddt_hidden: int = 128,
                 lddt_bins: int = 50) -> (ca: [N, 3], plddt: [N]) {
    """
    AlphaFold 2 monomer prediction model (simplified): input embedder, the 4-block extra MSA
    stack, 48 Evoformer blocks and the 8-layer shared structure module with its pLDDT head, as in
    the released models 3 to 5. Templates, recycling, all-atom side chains and the training heads
    are left out.
    """
    pair_mask = Unsqueeze(seq_mask, axis=1) .* Unsqueeze(seq_mask, axis=0)
    (msa, pair) = InputEmbedder(target_feat, msa_feat, residue_index;
                                msa_channel, pair_channel)
    extra = Linear(extra_msa_feat, out=extra_msa_channel)
    for i in 0:extra_blocks {
        (extra, pair) = EvoformerBlock(extra, pair, extra_msa_mask, pair_mask;
                                       msa_channel=extra_msa_channel, pair_channel,
                                       msa_heads, triangle_heads, outer, mid,
                                       global_column=true)
    }
    for i in 0:blocks {
        (msa, pair) = EvoformerBlock(msa, pair, msa_mask, pair_mask;
                                     msa_channel, pair_channel,
                                     msa_heads, triangle_heads,
                                     outer, mid)
    }
    single = Linear(msa[0], out=seq_channel)
    (ca, plddt) = StructureModule(single, pair, seq_mask;
                                  seq_channel, pair_channel,
                                  layers, heads=structure_heads, scalar_qk,
                                  scalar_v, point_qk, point_v,
                                  position_scale, lddt_hidden,
                                  lddt_bins)
}
```

- **Fidelity:** simplified to the monomer inference core: InputEmbedder (Algorithm 3), 48
  Evoformer blocks (Algorithm 6), the 8-layer weight-shared structure module (Algorithm 20) with
  Invariant Point Attention (Algorithm 22), and the pLDDT head (Algorithm 29). The defaults are
  the official monomer CASP14 configuration: MSA channel 256, pair channel 128, single channel
  384, 65 relative-position bins, 8 structure-module iterations, 12 heads, scalar q/k/v 16/16/16,
  point q/k/v 4/8, 50 pLDDT bins and `position_scale = 10.0`. The extra unclustered MSA stack
  (Algorithm 18: 4 blocks of 64 channels with global column attention, Algorithm 19) is part of
  the block as well, so the trunk is that of the released models 3 to 5. Left out: templates and
  the template pair stack, recycling (3 iterations), all-atom side-chain and torsion prediction,
  the distogram, masked-MSA, experimentally-resolved, pTM and PAE heads, the training losses,
  constrained relaxation and the MSA/template databases. All-atom coordinates would need the
  per-residue rigid-group and literature-position tables of `residue_constants`, and recycling
  needs those coordinates, so both stay out of a sheet; the model takes precomputed
  `target_feat`, `msa_feat`, `extra_msa_feat`, `residue_index` and masks and returns Cα
  coordinates and pLDDT.
- **Code findings:** the official JAX code uses biased `Linear` layers for all IPA scalar, point,
  pair and output projections even where the paper's algorithm listing omits biases; the
  structure-module transition has three `384 -> 384` linear layers (`num_layer_in_transition =
  3`) with ReLU after the first two and a residual before the final layer norm; monomer Evoformer
  blocks run the outer product mean after the MSA transition (`outer_product_mean.first =
  False`); standard MSA and triangle attention mask with `-1e9` (`Where`/`_SOFTMAX_MASK`), while
  IPA subtracts `1e5 * (1 - pair_mask)`; IPA scalar attention uses
  `1/sqrt(3 * num_scalar_qk)`, pair bias uses `sqrt(1/3)`, and point attention subtracts
  `0.5 * softplus(trainable_point_weights) * sqrt(1 / (3 * num_point_qk * 9/2)) * sum(dist²)`;
  triangle multiplication uses `ikc,jkc->ijc` (outgoing) and `kjc,kic->ijc` (incoming) with
  masked projections and input-derived gates; ending-node triangle attention transposes the
  first two axes of pair and mask before and after the core; relative positions clip to
  `[-32, 32]` and look up a `[65, 128]` table; backbone updates normalize `(1, b, c, d)` and
  compose `T_new = T_current ∘ T_update` (`R_new = R_old * R_update`,
  `t_new = t_old + R_old * t_update`); global column attention averages the queries with
  `mask_mean` (`eps = 1e-10`) and shares one key and value projection across the heads, but gates
  per sequence and head; pLDDT uses bin centers `(i + 0.5) / 50`; layer norm uses `eps = 1e-5`.
  The SiNND block reproduces these details and the official 3-linear transition.
- **Std ops:** `Unsqueeze`, `min`, `max`, `Gather`, `Linear`, `ReLU`, `LayerNorm`, `Rearrange`,
  `Reshape`, `Transpose`, `Sigmoid`, `sqrt`, `Softmax`, `Where`, `Sum`, `Stack`, `Softplus`,
  `Concat`, `Squeeze`, `const`, `Expand`, `zeros`.
- **Local layers:** `RelativePosition`, `InputEmbedder`, `Transition`, `OuterProductMean`,
  `TriangleMultiplication`, `TriangleAttentionCore`, `TriangleAttention`, `MSARowAttention`,
  `MSAColumnAttention`, `MSAColumnGlobalAttention`, `EvoformerBlock`, `PointsToGlobal`,
  `PointsToLocal`,
  `InvariantPointAttention`, `FoldIteration`, `PredictedLDDT` and `StructureModule`.
- **ONNX:** exports with `sinnd-onnx` at opset 23 / IR 11: 14,109 nodes, 4,889 initializers and
  92,702,032 parameters; inputs `target_feat [N, 22]`, `msa_feat [S, N, 49]`,
  `extra_msa_feat [E, N, 25]`, `residue_index [N]` (int64), `seq_mask [N]`, `msa_mask [S, N]`,
  `extra_msa_mask [E, N]`; outputs `ca [N, 3]` and `plddt [N]`; ops `MatMul` 2970, `Add` 2331,
  `Transpose` 2316, `Mul` 1449, `Reshape` 1392, `Unsqueeze` 1099, `LayerNormalization` 643,
  `Sigmoid` 520, `Softmax` 217, `Greater` 208, `Where` 208, `Slice` 153, `Relu` 122, `Sub` 105,
  `Concat` 96, `Div` 88, `Squeeze` 81, `Constant` 59, `ReduceSum` 17, `Sqrt` 16, `Softplus` 8,
  `Gather` 4, `Shape` 3, `Max` 1, `Min` 1, `Expand` 1, `ConstantOfShape` 1. `onnx.checker`
  accepts the full export, and an import back of a reduced export passes `sinnd-check`.
- **Fidelity check:** a reduced export (2 extra-MSA and 2 Evoformer blocks, 2 structure-module
  layers, MSA channel 16, pair 8, extra 8, single 12, 2 heads everywhere, scalar and point sizes
  2, outer 2, mid 4, pLDDT hidden 4 with 5 bins) with fan-in-scaled random weights was run in
  onnxruntime against an own NumPy transcription of the official JAX code. Over four seeds and two
  shapes the Cα coordinates of unpadded residues agree within 9.4e-6 Å and pLDDT within 6.1e-6.
  Padded residues differ by up to 9e-3 Å: their attention logits are all `-1e5` from the IPA mask,
  and adding that constant to logits of order one cancels most of the float32 mantissa. The
  official code masks the same way, so these outputs are meaningless in both. The trunk alone
  (single and pair representation after 2 extra-MSA and 2 Evoformer blocks) agrees within
  1.6e-6.


## References

- **Paper:** John Jumper, Richard Evans, Alexander Pritzel, Tim Green, Michael Figurnov, et al.,
  "Highly accurate protein structure prediction with AlphaFold", Nature 596, 583-589 (2021).
  <https://doi.org/10.1038/s41586-021-03819-2>
- **Code:** <https://github.com/google-deepmind/alphafold> (Apache-2.0; model parameters
  CC BY 4.0)
- **Reference implementation:** OpenFold, <https://github.com/aqlaboratory/openfold>;
  ColabFold, <https://github.com/sokrypton/ColabFold>
- **Further reading:** Richard Evans et al., "Protein complex prediction with AlphaFold-Multimer",
  bioRxiv (2022), <https://doi.org/10.1101/2021.10.04.463034>; Josh Abramson et al., "Accurate
  structure prediction of biomolecular interactions with AlphaFold 3", Nature 630, 493-500
  (2024), <https://doi.org/10.1038/s41586-024-07487-w>; Minkyung Baek et al., "Accurate
  prediction of protein structures and interactions using a three-track neural network", Science 373,
  871-876 (2021), <https://doi.org/10.1126/science.abj8754>; Milot Mirdita et al., "ColabFold:
  making protein folding accessible to all", Nature Methods 19, 679-682 (2022),
  <https://doi.org/10.1038/s41592-022-01488-1>
