---
name: RFdiffusion
aliases: [RFdiffusion, RoseTTAFold diffusion]
authors: [Joseph L. Watson, David Juergens, Nathaniel R. Bennett, Brian L. Trippe, Jason Yim, et al.]
organization: [University of Washington, Columbia University, Massachusetts Institute of Technology, Seoul National University]
published: 2023-07-11
venue: Nature 2023
field: science
fields: [science]
tags: [protein-design, diffusion-model, protein-structure-prediction, protein-folding, rosettafold, se3-transformer, equivariant, scientific-machine-learning, structural-biology]
parameters:
  RFdiffusion (Base checkpoint): 59.81M
  RFdiffusion (sheet block): 59.78M
license: BSD (code and weights), free for non-profit and for-profit use
sinnd: simplified
---

# RFdiffusion

RFdiffusion is a diffusion model for protein backbone design obtained by fine-tuning the RoseTTAFold
structure prediction network as a denoiser on noised protein structures. It generates protein
monomers, symmetric oligomers, binders and scaffolds around functional motifs or enzyme active sites
from simple geometric and sequence specifications, and it was validated both in silico and
experimentally across hundreds of designs.

## Purpose and applications

De novo protein design aims to create proteins with specified structures or functions: a stable
novel fold, a binder for a therapeutic target, a symmetric assembly, or a scaffold that holds a
catalytic or binding motif in its functional geometry. Physics-based and structure-prediction-based
hallucination methods struggled to generate diverse backbones, especially beyond about 100 residues,
and could not directly handle higher-order symmetry or multiple functional motifs. RFdiffusion turns
the pretrained RoseTTAFold structure network into a generative denoiser over residue rigid frames:
starting from Gaussian and rotational noise, it iteratively predicts clean backbone frames and
applies reverse diffusion steps, with optional conditioning on fixed motif coordinates and sequence,
symmetry groups, target interface hotspots, secondary structure/fold information or auxiliary
potentials. The base model designs monomers and motif scaffolds; fine-tuned variants design binders,
enzyme active sites, fold-conditioned proteins and sequence-inpainted motifs. In practice, designs
are paired with ProteinMPNN for sequence design and AlphaFold 2 (AF2) for in silico filtering.
Applications include de novo binders and vaccine immunogens, symmetric protein nanomaterials,
metal-binding assemblies, enzyme design and retrosynthetic active-site scaffolding.

## Key innovations

- **RoseTTAFold as an SE(3)-equivariant denoiser:** RFdiffusion fine-tunes the pretrained
  RoseTTAFold three-track network on forward-noised PDB structures, starting from the final RF
  weights rather than random initialization. The MSA, pair and structure tracks update residue
  frames and predict clean Cα positions and N-Cα-C frames at each timestep, with translation noise
  and Brownian motion on residue rotations; frame-aligned MSE-style losses and distogram/anglegram
  losses train the denoiser over up to 200 timesteps.
- **Self-conditioning:** the model receives its previous clean-structure prediction as an additional
  feature (`xyz_t` converted internally to distance and orientation features) and is trained with
  self-conditioning half of the time. This markedly improves design quality over an otherwise
  identical denoiser without previous-prediction conditioning.
- **Unified conditioning for protein design tasks:** the same denoiser accepts fixed motif
  coordinates and sequences, partial sequence masks (`inpaint_seq`), symmetry specifications,
  interface hotspot residues, fold/secondary-structure features and auxiliary guidance potentials,
  using a contig-map notation to specify built segments and fixed motifs. This makes unconditional
  generation, motif scaffolding, symmetric oligomer design, binder design and enzyme active-site
  scaffolding variants of one framework.
- **Symmetry-aware diffusion:** for any requested point group, the model samples frames for one
  monomer and copies them according to the symmetry group, resymmetrizing during the denoising
  trajectory; for large octahedral or icosahedral assemblies only the symmetry-axis subunits are
  modeled explicitly. This yields cyclic, dihedral, tetrahedral, octahedral and icosahedral designs
  that were not present in the training set.
- **ProteinMPNN/AF2 design loop:** RFdiffusion designs backbones and fixed motifs; sequences are
  assigned by ProteinMPNN and designs are filtered by AF2 and ESMFold re-prediction, with
  experimental characterization showing nanomolar binders, stable novel folds, symmetric assemblies
  and metal-binding sites.

## Architecture

Reference variant: the released `Base_ckpt` configuration, a RoseTTAFold-like three-track network
with residue dimensions `d_msa = 256` for the latent MSA, `d_msa_full = 64` for the extra MSA,
`d_pair = 128`, `d_templ = 64`, `d_state = 64` (from `SE3_param_topk` `l0_out_features`), 4 extra
blocks, 32 main blocks, 4 shared refiner iterations, 8 MSA heads, 4 pair heads, 4 template heads,
`d_hidden = 32`, `d_hidden_templ = 32`, 2 template pair blocks (4 heads, hidden 32), template
torsion hidden `d_tor = 30`, `d_t1d = 22`, `d_t2d = 44`, and dropout `p_drop = 0.15` during training
(omitted at inference). The full SE(3) transformer uses 1 layer, 32 channels, max degree 1, 4 heads,
`div = 4`, `l0_in_features = 8`, `l0_out_features = 8`, `l1_in_features = 3`, `l1_out_features = 2`
and `num_edge_features = 32`; the refiner/top-k SE(3) transformer uses `l0_in_features = 64`,
`l0_out_features = 64` and `num_edge_features = 64` with the same other settings.

The SiNND block models one denoising forward pass of the Base checkpoint. Inputs are
`msa_latent [B, N_seq, L, 48]` (masked-sequence MSA features), `msa_full [B, N_full, L, 25]` (extra
MSA), one-hot query `seq [B, L, 22]`, integer residue indices `idx [B, L]`, noised backbone
`xyz [B, L, 3, 3]` (N, Cα, C), template 1D features `t1d [B, T, L, 22]`, template torsions
`alpha_t [B, T, L, 30]`, template backbone `xyz_t [B, T, L, 3, 3]` and a residue mask
`motif_mask [B, L]` (unused with the checkpoint's `freeze_track_motif = false`). The latent
embedding projects the MSA with a linear layer and adds a sequence query embedding; the pair state
adds left and right sequence embeddings to a relative-position table `pos [65, 128]` indexed by the
clamped residue-index difference in `[-32, 32]`; the state is the sequence projection to 64
channels. The extra MSA is projected from 25 to 64 channels with its own query embedding. A recycle
module applies layer norms and projections to the zero previous MSA/pair/state tensors (so its
layer-norm biases and distance projection still contribute in the first pass, as in the reference)
and adds the resulting pair, state and row-0 MSA updates. Template features compute the exact 2D
template map from `xyz_t`: 37 Cβ distance one-hot bins (0.5 Å bins up to 20 Å), six sin/cos
orientation features (omega, theta, phi) gated by a close-residue mask and an all-ones mask plane
(44 channels total). These are concatenated with left/right `t1d`, projected to 64 channels, passed
through two biased axial pair attention blocks (`PairStr2Pair`) with 4 heads and hidden 32,
layer-normed and used to attend over the `T` templates for both pair and state; the state attention
uses `t1d` concatenated with `alpha_t` (30 channels) projected through a 64→64 ReLU MLP.

Each three-track block applies the MSA update (pair/state bias, tied row attention with 8 heads and
pair bias, column attention with either global mean query [extra blocks] or local sequence attention
[main blocks], and a 4× feed-forward), an MSA-to-pair outer-product update with
`mid = d_hidden / 2`, two biased axial pair attention blocks and a pair MLP, then the structure
track `Str2Str`: layer-normed query MSA row, pair and state; a linear embedding of the concatenated
MSA row and state (`l0_in = 8` for extra/main blocks) with a layer norm; pair embeddings with
neighbor residue separation and Cβ RBF features (`edge = 32`); and a degree-{0,1} SE(3)-Transformer
(`l0_out = 8`, `l1_out = 2`) that predicts a 3-vector translation offset and a 3-vector rotation
update per residue. The translation offset is divided by 10 and the rotation vector by 100,
normalized as a quaternion `(1, b, c, d)`, converted to a rotation matrix and composed with the
current frame; the updated frame transforms the centered backbone. The structure track also runs the
side-chain/torsion predictor `SCPred`, whose 20 outputs reshape to 10 cos/sin pairs. Before the
extra blocks the state is projected 64→8; after the 32 main blocks it is projected 8→64
(`proj_state` / `proj_state2`). Four shared refiner iterations then run `Str2Str` with
`l0_in = l0_out = 64`, `edge = 64` and the official neighbor graph (the 64 closest residues per row
by Cα distance, plus every pair closer than 32 in the sequence), keeping the MSA/pair inputs and
updating the frames, state and torsions. The output Cα coordinates are the transformed Ca atoms;
pLDDT is the softmax expectation over 50 distance bins with centers `1/50, ..., 1` applied to a
linear projection of the final state to 50 logits; torsions are the final refiner `SCPred` output
`[B, L, 10, 2]`.

| Stage | Operation | Output shape |
|---|---|---|
| Inputs | masked-sequence MSA 48, extra MSA 25, sequence one-hot 22, residue index, N/Cα/C backbone, template 1D 22, template torsions 30, template backbone, motif mask | `msa_latent [B, N_seq, L, 48]`, `msa_full [B, N_full, L, 25]`, `xyz [B, L, 3, 3]`, `t1d [B, T, L, 22]`, `alpha_t [B, T, L, 30]`, `xyz_t [B, T, L, 3, 3]` |
| Latent embedding | linear `48 -> 256` plus query embedding `22 -> 256`; pair left/right `22 -> 128` plus clamped relative position table `65 x 128`; state sequence projection `22 -> 64` | `msa [B, N_seq, L, 256]`, `pair [B, L, L, 128]`, `state [B, L, 64]` |
| Extra embedding | linear `25 -> 64` plus query embedding `22 -> 64` | `msa_full [B, N_full, L, 64]` |
| Recycle | layer norms of zero previous state/pair/MSA; left/right expanded state; Cβ distance RBF 36; pair projection; add row-0 MSA, pair and state updates | `msa [B, N_seq, L, 256]`, `pair [B, L, L, 128]`, `state [B, L, 64]` |
| Template embedding | template 2D map 44 channels from `xyz_t`; concatenate t2d with left/right `t1d`, linear `90 -> 64`; 2 `PairStr2Pair` blocks (4 heads, hidden 32), layer norm; template attention over `T` for pair and state; t1d+torsions MLP `52 -> 64 -> 64` | `pair [B, L, L, 128]`, `state [B, L, 64]` |
| State projects | `proj_state : 64 -> 8` before extra blocks; `proj_state2 : 8 -> 64` before refiner | `state [B, L, 8]`, later `[B, L, 64]` |
| Extra blocks ×4 | MSA width 64, 8 heads, hidden 8, global column attention; MSA2Pair, PairStr2Pair; SE(3) structure track `8 -> 8`, edge 32 | `msa_full [B, N_full, L, 64]`, `pair [B, L, L, 128]`, `rot [B, L, 3, 3]`, `trans [B, L, 3]`, `state [B, L, 8]` |
| Main blocks ×32 | MSA width 256, 8 heads, hidden 32, local column attention; MSA2Pair, PairStr2Pair; SE(3) structure track `8 -> 8`, edge 32 | `msa [B, N_seq, L, 256]`, `pair [B, L, L, 128]`, `rot [B, L, 3, 3]`, `trans [B, L, 3]`, `state [B, L, 8]` |
| Refiner ×4 | shared `Str2Str` with `l0_in = l0_out = 64`, edge 64, top-64 neighbor graph; `SCPred` torsions | `rot [B, L, 3, 3]`, `trans [B, L, 3]`, `state [B, L, 64]`, `torsions [B, L, 10, 2]` |
| Outputs | transform N/Cα/C by final frames; Cα slice; 50-bin pLDDT expectation; final SCPred torsions | `ca [B, L, 3]`, `plddt [B, L]`, `torsions [B, L, 10, 2]` |

The SiNND block has 59,784,918 parameters. The released `Base_ckpt` state dict has 59,808,046
parameters; the 23,128 difference is exactly the omitted auxiliary heads (`c6d_pred` 16,770,
`aa_pred` 5,397 and `exp_pred` 961). The 32 main blocks account for 57,013,888 parameters (1,781,684
each); the extra blocks, shared refiner, embeddings, template stack, recycle module, state
projections and lddt projection make up the rest. A tiny reduced configuration (`n_extra = 1`,
`n_main = 1`, `n_ref = 1`, `d_msa = 8`, `d_msa_full = 4`, `d_pair = 8`, `d_templ = 8`,
`d_hidden = d_hidden_templ = 4`, 2 heads each, SE(3) channels 8 with `l0_in = l0_out = 8`, edge 8)
has 286,370 parameters, matching the official tiny model's 287,778 minus 1,408 omitted-head
parameters. The released `Base_ckpt` configuration has `d_time_emb = 0` and no timestep-embedding
weights; the public `RoseTTAFoldModule` does not create a timestep embedder, and the block omits
timestep conditioning.

## Features

- **Design modality:** designs protein backbones, not sequences; sequence design is done separately
  (typically with ProteinMPNN), and designs are filtered by AF2/ESMFold re-prediction. The block
  takes residue-level MSA, pair, state, backbone, template and motif-mask features and returns
  backbone Cα coordinates, normalized per-residue pLDDT-like values and 10 side-chain/backbone
  torsion cos/sin pairs.
- **Conditioning:** supports unconditional monomer generation, motif scaffolding with fixed 3D motif
  coordinates and sequence, partial sequence masking (`inpaint_seq`), symmetric
  cyclic/dihedral/tetrahedral/octahedral/icosahedral oligomer design with resymmetrization, binder
  design with target interface hotspots, fold/secondary-structure conditioning, and auxiliary
  contact/guidance potentials. The SiNND block exposes only the denoiser forward pass (fixed motif
  coordinates/templates and masking are supplied through its tensors), not the sampler, contig map
  or potential machinery.
- **Context and resolution:** residue-level representation; pair and template features and the
  structure graph scale quadratically with sequence length `L`. The paper validates unconditional
  monomers up to 600 residues and AF2/ESMFold-repredicted designs up to about 400 residues;
  practical designs are usually 50-300 residues. The block uses symbolic sequence lengths; the
  trunk's structure graph is complete (`L²` edges, as in the reference), the refiner's is the top-64
  neighbor graph.
- **Diffusion:** trained over 200 timesteps with Gaussian translation noise and Brownian rotation
  noise, self-conditioning (condition on the previous structure prediction), frame MSE-style losses
  plus distogram/anglegram losses, and no recycling during training; the official README default at
  inference is 50 timesteps (often 15-20 steps suffice).
- **Checkpoints:** eight are released: `Base_ckpt.pt` (monomer, motif and symmetric design) and
  `Base_epoch8_ckpt.pt`; `Complex_base_ckpt.pt`, `Complex_Fold_base_ckpt.pt` and the experimental
  `Complex_beta_ckpt.pt` (complex fine-tunes for binder design, optionally with
  secondary-structure/fold conditioning or a wider topology mix); `InpaintSeq_ckpt.pt` and
  `InpaintSeq_Fold_ckpt.pt` (sequence inpainting, `inpaint_seq`); and `ActiveSite_ckpt.pt`, which
  holds very small motifs such as enzyme active sites in place. The weights are distributed by the
  Institute for Protein Design.
- **Inference cost:** the paper reports generating a 100-residue design in about 11 s with 15 steps
  on an NVIDIA RTX A4000, versus about 8.5 min for RF Hallucination; 50 steps is the public default
  and longer proteins need more time and memory.

## Compute and data

- **Training data:** monomer structures from the Protein Data Bank used for RoseTTAFold pretraining.
  The base model was trained on 20% unconditional examples and 80% motif-conditional examples (a
  contiguous motif is held at its true sequence and coordinates); training starts from the final
  RoseTTAFold weights and does not use recycling. Training examples noise Cα coordinates with 3D
  Gaussian noise and residue rotations with Brownian motion on `SO(3)` over up to 200 timesteps;
  self-conditioning uses the model's previous `X0` prediction on half of examples.
- **Losses and optimization:** a frame loss `L_Frame` combining clamped translation distances and
  rotation matrix errors over structure-module iterations, plus a distogram and anglegram
  cross-entropy term `L_2D` (weighted by `w_2D`). The released checkpoint config uses
  `p_drop = 0.15`, `T = 50` diffusion steps and `use_motif_timestep = true` (the public forward
  currently has no timestep-embedding parameters, `d_time_emb = 0`). Fine-tuned variants are trained
  for protein-protein interaction/binder design (complex fine-tuning and fold-conditioned complex
  fine-tuning), enzyme active-site scaffolding with minimal catalytic motifs, and sequence
  inpainting.
- **Results:** unconditional generation produces diverse α/β and mixed folds that are accurately
  re-predicted by AF2 and ESMFold up to about 400 residues and differ from known PDB structures
  increasingly with length; six 300-residue and three 200-residue designs were experimentally
  characterized as folded, thermostable proteins. RFdiffusion strongly outperforms Hallucination
  with RF on unconditional monomer generation and is more compute efficient. With fold conditioning,
  in silico success rates are 42.5% for TIM barrels and 54.1% for NTF2 folds; 8 of 11 TIM-barrel
  designs were soluble, thermostable and consistent with circular dichroism. On a 25-problem
  motif-scaffolding benchmark, RFdiffusion solves 23 problems versus 15 for Hallucination and 19 for
  RFjoint Inpainting; scaffolding the p53 helix with a complex-fine-tuned model yielded 55 binding
  designs out of 95 tested and affinities of 0.5 and 0.7 nM for MDM2 (versus 600 nM for the native
  p53 peptide).
- **Symmetric assemblies and metal binding:** RFdiffusion generated cyclic, dihedral, tetrahedral
  and icosahedral designs, including TIM-barrel-like C6/C8 barrels and a 15-nm porous icosahedron
  (HE0902); SEC confirmed 38 D2, 7 D3 and 3 D4 designs, and nsEM/cryo-EM reconstructions matched
  several design models. C4-symmetric assemblies scaffolded square-planar Ni²⁺-binding histidine
  sites with dissociation constants below 20 nM, and C3 designs rigidly presented three AHB2 domains
  against the SARS-CoV-2 spike trimer.
- **Binders and enzyme scaffolds:** in binder campaigns against five targets (influenza HA, IL-7Rα,
  PD-L1, insulin receptor and TrkA), the overall experimental binding success rate was 19% across 95
  designs per target, with nanomolar binders (about 30 nM for HA and IL-7Rα); the cryo-EM structure
  of the HA_20 binder in complex with influenza HA closely matched the design model (backbone
  r.m.s.d. about 0.6 Å). Fine-tuned models scaffolded enzyme active sites across EC1-5, including a
  retroaldolase active-site triad with an implicit substrate potential.

## Common deviations

| Variant | Year | Change | Sheet |
|---|---|:--:|---|
| RFdiffusion Base | 2023 | Base model for unconditional monomer, motif scaffolding and symmetric oligomer design; 59.8M parameters | — |
| RFdiffusion Complex | 2023 | Fine-tuned on protein complexes for binder design and complex-context motif scaffolding | — |
| RFdiffusion Complex Fold | 2023 | Complex fine-tune with secondary-structure and block-adjacency (fold) conditioning | — |
| RFdiffusion InpaintSeq | 2023 | Sequence-inpainting fine-tune masking motif sequence identities (`inpaint_seq`) | — |
| RFdiffusion enzyme fine-tune | 2023 | Task-specific fine-tune for scaffolding enzyme active sites from minimal catalytic motifs | — |

## Lineage

- **Predecessors:** RoseTTAFold (Baek et al., 2021) for the three-track MSA/pair/structure
  architecture and pretrained weights; RFjoint Inpainting (Wang et al., 2022) for motif scaffolding
  by structure prediction; DDPM/score-based diffusion and Brownian motion on `SO(3)` for the
  generative process; SE(3)-Transformer and IPA-style residue frames for rotation-equivariant
  structure updates; ProteinMPNN (Dauparas et al., 2022) as the companion sequence-design method.
- **Successors:** later RFdiffusion variants and RFdiffusion-based design pipelines (including
  RFpeptides for macrocycle design and complex/enzyme fine-tuned models) and diffusion-based protein
  design methods that build on its frame-denoising formulation; AlphaFold 3 and related all-atom or
  ligand-aware design models extend the broader structure-prediction-to-design direction.

## Strengths and weaknesses

### Strengths

- One framework covers unconditional monomer design, motif scaffolding, symmetric oligomers, binders
  and enzyme active-site scaffolds, with strong in silico and experimental success across hundreds
  of designs.
- Starts from pretrained RoseTTAFold weights, giving accurate residue-frame updates,
  SE(3)-equivariant geometry and strong performance with far less compute than RF Hallucination
  (about 11 s for 100 residues on an RTX A4000 at 15 steps).
- Self-conditioning, frame losses and symmetry handling substantially improve design quality and
  enable large novel assemblies and diverse folds not present in the PDB.
- Compact 59.8M-parameter network with openly available code and weights (BSD/free use), multiple
  task-specific fine-tuned checkpoints, and an active ecosystem of inference tools and derivatives.
- Works well with separate sequence design and filtering (ProteinMPNN + AF2/ESMFold), which lets
  backbone generation and sequence assignment be improved independently.

### Weaknesses

- Designs backbones only; sequences must be designed separately and designs filtered by structure
  prediction, adding a multi-stage pipeline and experimental screening.
- The released model does not explicitly model ligands, nucleic acids or side-chain atoms during
  diffusion; enzyme and small-molecule tasks rely on minimal motif inputs, explicit sidechain
  coordinates or auxiliary potentials, and small-molecule pockets remain limited.
- Diffusion inference requires many network evaluations (typically 15-50 steps, trained over 200),
  and pair/template attention and the structure graph scale quadratically with sequence length,
  limiting very long proteins and making trajectories compute-heavy.
- The base model needs task-specific fine-tuning for enzyme active sites, protein complexes/fold
  conditioning and sequence inpainting; symmetry, contigs and potentials live in the surrounding
  inference code rather than the network.
- The simplified SiNND block leaves out the auxiliary heads (`c6d_pred`, `aa_pred`, `exp_pred`),
  dropout, timestep conditioning (absent from the public checkpoint) and the
  diffusion/contig/symmetry sampler. Its outputs are backbone Cα, normalized pLDDT and torsions, not
  all-atom coordinates.

## SiNND

```sinnd
import std.nn

layer Cross(a: [S..., 3], b: [S..., 3]) -> (y: [S..., 3]) {
    """Elementwise cross product of last-dim 3-vectors."""
    y = Stack(a[..., 1] .* b[..., 2] - a[..., 2] .* b[..., 1],
              a[..., 2] .* b[..., 0] - a[..., 0] .* b[..., 2],
              a[..., 0] .* b[..., 1] - a[..., 1] .* b[..., 0], axis=-1)
}

layer Swap12(x: [B, L, L, C]) -> (y: [B, L, L, C]) {
    """Swap the two middle axes of a rank-4 pair tensor."""
    y = Rearrange(x, [B, I, J, C], [B, J, I, C])
}

layer PairDist(a: [B, L, 3], b: [B, L, 3]) -> (d: [B, L, L]) {
    """Pairwise Euclidean distance of two point sets."""
    diff = Unsqueeze(a, axis=2) .- Unsqueeze(b, axis=1)
    d = sqrt(Sum(diff .* diff, axes=-1))
}

layer RBF(x: [S...]) -> (y: [S..., 36]) {
    """Distance radial basis with 36 centers from 0 to 20 and sigma 20/36."""
    mu = (20.0 / 35.0) * arange(36, step=1.0)
    let sigma = 20.0 / 36.0
    diff = Unsqueeze(x, axis=-1) .- mu
    y = exp(-((diff / sigma) .* (diff / sigma)))
}

layer Dihedral(a: [N, L, L, 3], b: [N, L, L, 3], c: [N, L, L, 3], d: [N, L, L, 3])
    -> (y: [N, L, L]) {
    """Dihedral angle of four atom planes along the last axis."""
    b0 = a - b
    b1 = c - b
    b2 = d - c
    b1n = b1 ./ (sqrt(Sum(b1 .* b1, axes=-1, keepdims=true)) + 1e-12)
    v = b0 - Sum(b0 .* b1n, axes=-1, keepdims=true) .* b1n
    w = b2 - Sum(b2 .* b1n, axes=-1, keepdims=true) .* b1n
    x = Sum(v .* w, axes=-1)
    yv = Sum(Cross(b1n, v) .* w, axes=-1)
    y = atan2(yv, x)
}

layer TemplateT2D(x: [N, L, 3, 3]) -> (t2d: [N, L, L, 44]) {
    """
    Exact template 2D features: 37-bin C-beta distance one-hot, masked omega/theta/phi
    sin and cos (6), and an all-ones mask plane.
    """
    atom_n = x[:, :, 0, :]
    ca = x[:, :, 1, :]
    c_at = x[:, :, 2, :]
    bvec = ca - atom_n
    cvec = c_at - ca
    cb = -0.58273431 * Cross(bvec, cvec) + 0.56802827 * bvec - 0.54067466 * cvec + ca
    raw = PairDist(cb, cb)
    ramp = arange(L, step=1.0)
    sep = Unsqueeze(ramp, axis=1) .- Unsqueeze(ramp, axis=0)
    diag = Expand(Where(Equal(sep, 0.0), 1.0, 0.0), [N, L, L])
    is_diag = diag .> 0.5
    dist6 = Where(is_diag, 999.9, Where(raw .< 20.0, raw, 999.9))
    close = Where(is_diag, 0.0, Where(raw .< 20.0, 1.0, 0.0))
    ca_i = Expand(Unsqueeze(ca, axis=2), [N, L, L, 3])
    cb_i = Expand(Unsqueeze(cb, axis=2), [N, L, L, 3])
    n_i = Expand(Unsqueeze(atom_n, axis=2), [N, L, L, 3])
    ca_j = Expand(Unsqueeze(ca, axis=1), [N, L, L, 3])
    cb_j = Expand(Unsqueeze(cb, axis=1), [N, L, L, 3])
    omega = Dihedral(ca_i, cb_i, cb_j, ca_j)
    theta = Dihedral(n_i, ca_i, cb_i, cb_j)
    vi = ca_i - cb_i
    vj = cb_j - cb_i
    vn = vi ./ (sqrt(Sum(vi .* vi, axes=-1, keepdims=true)) + 1e-12)
    wn = vj ./ (sqrt(Sum(vj .* vj, axes=-1, keepdims=true)) + 1e-12)
    vw = min(max(Sum(vn .* wn, axes=-1), -1.0), 1.0)
    phi = atan2(sqrt(max(1.0 .- (vw .* vw), 0.0)), vw)
    orien = Stack(sin(omega), sin(theta), sin(phi),
                  cos(omega), cos(theta), cos(phi), axis=-1)
    orien = orien .* Unsqueeze(close, axis=-1)
    parts = for k in 0:37 {
        if k == 0 {
            is_bin = dist6 .<= 2.5
        } else if k == 36 {
            is_bin = dist6 .> 20.0
        } else {
            is_bin = And(dist6 .<= 2.5 + 0.5 * k, dist6 .> 2.5 + 0.5 * (k - 1))
        }
        yield Where(is_bin, 1.0, 0.0)
    }
    dist_onehot = Stack(parts..., axis=-1)
    mask_plane = ones(shape=[N, L, L, 1])
    t2d = Concat(Concat(dist_onehot, orien, axis=-1), mask_plane, axis=-1)
}

layer FeedForward(x: [B..., C]; factor: int) -> (y: [B..., C]) {
    """Pre-norm residual-layer MLP without the outer residual (called as x + FF(x))."""
    y = Linear(ReLU(Linear(LayerNorm(x, eps=1e-5), out=C * factor)), out=C)
}

layer TemplateAttention(query: [M, Q, Dq], key: [M, K, Dk], value: [M, K, Dk];
                        heads: int, hidden: int, out: int) -> (y: [M, Q, out]) {
    """Multi-head attention with separate query/key channels and no biases on q/k/v."""
    let scale = 1.0 / sqrt(1.0 * hidden)
    q = Reshape(Linear(query, out=heads * hidden, use_bias=false) * scale,
                [M, Q, heads, hidden])
    k = Reshape(Linear(key, out=heads * hidden, use_bias=false), [M, K, heads, hidden])
    v = Reshape(Linear(value, out=heads * hidden, use_bias=false), [M, K, heads, hidden])
    q_r = Rearrange(q, [M, Q, H, Dh], [M, H, Q, Dh])
    k_r = Rearrange(k, [M, K, H, Dh], [M, H, K, Dh])
    v_r = Rearrange(v, [M, K, H, Dh], [M, H, K, Dh])
    scores = Reshape(Reshape(q_r, [M * heads, Q, hidden])
                     * Transpose(Reshape(k_r, [M * heads, K, hidden])),
                     [M, heads, Q, K])
    attn = Softmax(scores, axis=-1)
    o = Reshape(attn, [M * heads, Q, K]) * Reshape(v_r, [M * heads, K, hidden])
    o = Rearrange(o, [(M, heads), Q, Dh], [M, Q, (heads, Dh)])
    y = Linear(o; out)
}

layer BiasedAxialAttention(pair: [B, L, L, C], bias: [B, L, L, C];
                           heads: int, hidden: int, is_row: bool)
    -> (out: [B, L, L, C]) {
    """
    Reference axial attention with coordinate bias, reproducing the literal axis order of the
    einsum contractions, the sqrt(L) key scaling and the row permutation.
    """
    if is_row {
        p0 = Swap12(pair)
        b0 = Swap12(bias)
    } else {
        p0 = pair
        b0 = bias
    }
    p = LayerNorm(p0, eps=1e-5)
    b = LayerNorm(b0, eps=1e-5)
    q = Reshape(Linear(p, out=heads * hidden, use_bias=false), [B, L, L, heads, hidden])
    k = Reshape(Linear(p, out=heads * hidden, use_bias=false), [B, L, L, heads, hidden])
    v = Reshape(Linear(p, out=heads * hidden, use_bias=false), [B, L, L, heads, hidden])
    bias_h = Linear(b, out=heads, use_bias=false)
    gate = Sigmoid(Linear(p, out=heads * hidden))
    q = q * (1 / sqrt(1.0 * hidden))
    k = k ./ sqrt(zeros([1]) .+ L)
    q_r = Rearrange(q, [B, P1, P2, Hd, Dh], [B, Hd, P2, P1, Dh])
    k_r = Rearrange(k, [B, P1, P2, Hd, Dh], [B, Hd, P2, P1, Dh])
    q_flat = Reshape(q_r, [B * heads, L, L * hidden])
    k_flat = Reshape(k_r, [B * heads, L, L * hidden])
    scores = Reshape(q_flat * Transpose(k_flat), [B, heads, L, L])
    scores = Rearrange(scores, [B, Hd, Q1, Q2], [B, Q1, Q2, Hd]) + bias_h
    attn = Softmax(scores, axis=-2)
    attn_flat = Rearrange(attn, [B, Q1, Q2, Hd], [(B, Hd), Q1, Q2])
    v_r = Rearrange(v, [B, P1, P2, Hd, Dh], [B, Hd, P2, P1, Dh])
    v_flat = Reshape(v_r, [B * heads, L, L * hidden])
    out_h = attn_flat * v_flat
    out_5 = Reshape(out_h, [B, heads, L, L, hidden])
    out_5 = Rearrange(out_5, [B, Hd, A1, A2, Dh], [B, A1, A2, Hd, Dh])
    out_flat = Reshape(out_5, [B, L, L, heads * hidden])
    out = Linear(gate .* out_flat, out=C)
    if is_row {
        out = Swap12(out)
    } else {
        out = out * 1.0
    }
}

layer PairStr2Pair(pair: [M, L, L, P], rbf: [M, L, L, 36];
                   heads: int, hidden: int) -> (y: [M, L, L, P]) {
    """Two biased axial attention blocks and a 2x MLP over a pair representation."""
    r = Linear(ReLU(Linear(rbf, out=hidden)), out=P)
    p = pair + BiasedAxialAttention(pair, r; heads, hidden, is_row=true)
    p = p + BiasedAxialAttention(p, r; heads, hidden, is_row=false)
    y = p + FeedForward(p; factor=2)
}

layer MSARowAttentionWithBias(msa: [B, S, L, C], pair: [B, L, L, P];
                              heads: int, hidden: int)
    -> (y: [B, S, L, C]) {
    """Tied row attention over MSA positions with p sequence weights, pair bias and gate."""
    x = LayerNorm(msa, eps=1e-5)
    p = LayerNorm(pair, eps=1e-5)
    tar = x[:, 0]
    sw_q = Reshape(Linear(tar, out=heads * hidden), [B, L, heads, hidden])
    sw_k = Reshape(Linear(x, out=heads * hidden), [B, S, L, heads, hidden])
    sw_q = sw_q * (1 / sqrt(1.0 * hidden))
    sw = Sum(Unsqueeze(sw_q, axis=1) .* sw_k, axes=-1, keepdims=true)
    sw = Softmax(sw, axis=1)
    q = Reshape(Linear(x, out=heads * hidden, use_bias=false),
                [B, S, L, heads, hidden])
    k = Reshape(Linear(x, out=heads * hidden, use_bias=false),
                [B, S, L, heads, hidden])
    v = Reshape(Linear(x, out=heads * hidden, use_bias=false),
                [B, S, L, heads, hidden])
    bias_h = Linear(p, out=heads, use_bias=false)
    gate = Sigmoid(Linear(x, out=heads * hidden))
    q = q .* sw
    k = k * (1 / sqrt(1.0 * hidden))
    q_r = Rearrange(q, [B, S, Q, Hd, Dh], [B, Hd, Q, S, Dh])
    k_r = Rearrange(k, [B, S, K, Hd, Dh], [B, Hd, K, S, Dh])
    q_flat = Reshape(q_r, [B * heads, L, S * hidden])
    k_flat = Reshape(k_r, [B * heads, L, S * hidden])
    attn = Reshape(q_flat * Transpose(k_flat), [B, heads, L, L])
    attn = Rearrange(attn, [B, Hd, Q, K], [B, Q, K, Hd]) + bias_h
    attn = Softmax(attn, axis=-2)
    attn_h = Rearrange(attn, [B, Q, K, Hd], [B, Hd, Q, K])
    attn_exp = Expand(Unsqueeze(attn_h, axis=2), [B, heads, S, L, L])
    attn_flat = Reshape(attn_exp, [B * heads * S, L, L])
    v_r = Rearrange(v, [B, S, K, Hd, Dh], [B, Hd, S, K, Dh])
    v_flat = Reshape(v_r, [B * heads * S, L, hidden])
    out = attn_flat * v_flat
    out = Reshape(out, [B, heads, S, L, hidden])
    out = Rearrange(out, [B, Hd, S, Q, Dh], [B, S, Q, Hd, Dh])
    out = Reshape(out, [B, S, L, heads * hidden])
    y = Linear(gate .* out, out=C)
}

layer MSAColAttention(msa: [B, S, L, C]; heads: int, hidden: int)
    -> (y: [B, S, L, C]) {
    """Column attention across MSA sequences at every residue position, gated."""
    x = LayerNorm(msa, eps=1e-5)
    let scale = 1 / sqrt(1.0 * hidden)
    q = Reshape(Linear(x, out=heads * hidden, use_bias=false),
                [B, S, L, heads, hidden]) * scale
    k = Reshape(Linear(x, out=heads * hidden, use_bias=false),
                [B, S, L, heads, hidden])
    v = Reshape(Linear(x, out=heads * hidden, use_bias=false),
                [B, S, L, heads, hidden])
    gate = Sigmoid(Linear(x, out=heads * hidden))
    q_r = Rearrange(q, [B, Ns, L, Hd, Dh], [B, L, Hd, Ns, Dh])
    k_r = Rearrange(k, [B, Ns, L, Hd, Dh], [B, L, Hd, Ns, Dh])
    q_flat = Reshape(q_r, [B * L * heads, S, hidden])
    k_flat = Reshape(k_r, [B * L * heads, S, hidden])
    attn = q_flat * Transpose(k_flat)
    attn = Reshape(attn, [B, L, heads, S, S])
    attn = Softmax(attn, axis=-1)
    v_r = Rearrange(v, [B, Ns, L, Hd, Dh], [B, L, Hd, Ns, Dh])
    v_flat = Reshape(v_r, [B * L * heads, S, hidden])
    out = Reshape(attn, [B * L * heads, S, S]) * v_flat
    out = Reshape(out, [B, L, heads, S, hidden])
    out = Rearrange(out, [B, L, Hd, Ns, Dh], [B, Ns, L, Hd, Dh])
    out = Reshape(out, [B, S, L, heads * hidden])
    y = Linear(gate .* out, out=C)
}

layer MSAColGlobalAttention(msa: [B, S, L, C]; heads: int, hidden: int)
    -> (y: [B, S, L, C]) {
    """Global column attention: mean query over the MSA, then broadcast to every row."""
    x = LayerNorm(msa, eps=1e-5)
    q_all = Reshape(Linear(x, out=heads * hidden, use_bias=false),
                    [B, S, L, heads, hidden])
    q = Mean(q_all, axes=1)
    k = Linear(x, out=hidden, use_bias=false)
    v = Linear(x, out=hidden, use_bias=false)
    gate = Sigmoid(Linear(x, out=heads * hidden))
    q = q * (1 / sqrt(1.0 * hidden))
    attn = Reshape(q, [B * L, heads, hidden]) *
        Transpose(Rearrange(k, [B, S, L, Dh], [(B, L), S, Dh]))
    attn = Reshape(attn, [B, L, heads, S])
    attn = Softmax(attn, axis=-1)
    v_flat = Rearrange(v, [B, S, L, Dh], [(B, L), S, Dh])
    out = Reshape(attn, [B * L, heads, S]) * v_flat
    out = Reshape(out, [B, L, heads * hidden])
    out = Reshape(out, [B, 1, L, heads * hidden])
    y = Linear(gate .* out, out=C)
}

layer MSAPairStr2MSA(msa: [B, S, L, C], pair: [B, L, L, P], rbf: [B, L, L, 36],
                     state_feat: [B, L, D]; heads: int, hidden: int, global_attn: bool)
    -> (y: [B, S, L, C]) {
    """MSA track update: pair+state bias, row attention, column attention and 4x MLP."""
    pair_n = LayerNorm(pair, eps=1e-5)
    pair_b = Linear(Concat(pair_n, rbf, axis=-1), out=P)
    state_n = LayerNorm(state_feat, eps=1e-5)
    state_p = Linear(state_n, out=C)
    row0 = Where(Equal(arange(S, step=1.0), 0.0), 1.0, 0.0)
    msa = msa + Reshape(row0, [1, S, 1, 1]) .* Unsqueeze(state_p, axis=1)
    msa = msa + MSARowAttentionWithBias(msa, pair_b; heads, hidden)
    if global_attn {
        msa = msa + MSAColGlobalAttention(msa; heads, hidden)
    } else {
        msa = msa + MSAColAttention(msa; heads, hidden)
    }
    y = msa + FeedForward(msa; factor=4)
}

layer MSA2Pair(msa: [B, S, L, C], pair: [B, L, L, P]; mid: int, out: int)
    -> (y: [B, L, L, P]) {
    """Outer product of two MSA projections summed over sequences, projected to pair."""
    x = LayerNorm(msa, eps=1e-5)
    left = Linear(x, out=mid)
    right = Linear(x, out=mid) ./ (zeros([1]) .+ S)
    left_mat = Rearrange(left, [B, S, L, mid], [B, (L, mid), S])
    right_mat = Reshape(right, [B, S, L * mid])
    prod = Reshape(left_mat * right_mat, [B, L, mid, L, mid])
    prod = Rearrange(prod, [B, P1, I1, P2, I2], [B, P1, P2, I1, I2])
    prod = Linear(Reshape(prod, [B, L, L, mid * mid]); out)
    y = pair + prod
}

layer RadialProfile(edge: [B, L, L, E]; cin: int, cout: int, freq: int)
    -> (y: [B, L, L, cout, cin, freq]) {
    """Invariant edge MLP producing TFN radial weights for one input/output degree pair."""
    h = Linear(edge, out=32)
    h = ReLU(LayerNorm(h, eps=1e-5))
    h = Linear(h, out=32)
    h = ReLU(LayerNorm(h, eps=1e-5))
    raw = Linear(h, out=freq * cin * cout, use_bias=false)
    y = Reshape(raw, [B, L, L, cout, cin, freq])
}

layer SE3Linear(x: [B, L, C, D]; out: int) -> (y: [B, L, out, D]) {
    """SE(3) LinearSE3 channel map applied independently to every degree component."""
    y = Transpose(Linear(Transpose(x); out, use_bias=false))
}

layer SE3Norm(h0: [B, L, C, 1], h1: [B, L, C, 3])
    -> (o0: [B, L, C, 1], o1: [B, L, C, 3]) {
    """NormSE3: group-normalized nonlinearity on the per-degree feature norms."""
    let clamp = 5.9604644775390625e-08
    n0 = max(sqrt(Sum(h0 .* h0, axes=-1, keepdims=true)), clamp)
    n1 = max(sqrt(Sum(h1 .* h1, axes=-1, keepdims=true)), clamp)
    fused = Concat(n0, n1, axis=2)
    g = ReLU(GroupNorm(Reshape(fused, [B * L, 2 * C]), groups=2, eps=1e-5))
    g = Reshape(g, [B, L, 2 * C, 1])
    (g0, g1) = Split(g, (C, C), axis=2)
    o0 = (h0 ./ n0) .* g0
    o1 = (h1 ./ n1) .* g1
}

layer Contract3(r: [B, L, L, O, C], f: [B, L, L, C, 3])
    -> (y: [B, L, L, O, 3]) {
    """Contract radial frequency weights over channels with a 3-vector feature field."""
    y = Sum(Unsqueeze(r, axis=-1) .* Unsqueeze(f, axis=3), axes=-2)
}

layer SE3Transformer(rel: [B, L, L, 3], node0: [B, L, C0, 1],
                     node1: [B, L, C1, 3], edge: [B, L, L, E], valid: [B, L, L];
                     channels: int, heads: int, div: int,
                     l0_out: int, l1_out: int)
    -> (state_feat: [B, L, l0_out], offset: [B, L, l1_out, 3]) {
    """
    One SE(3)-Transformer attention block plus final TFN convolution, specialized to
    degrees {0, 1} and a single layer with scalar edge features (PARTIAL fusion).
    """
    let cq = channels / div
    let cph = cq / heads
    let hq = cq * 4 / heads
    assert channels % div == 0, "`div` must divide `channels`"
    assert cq % heads == 0, "`heads` must divide `channels / div`"
    param kernel_self_0: [channels, l0_out]
    param kernel_self_1: [channels, l1_out]
    let y0 = 0.28209479177387814
    let c0 = 0.16286750396763996
    let c1 = 0.19947114020071635
    let c2 = 0.34549414947133544
    r_mag = sqrt(Sum(rel .* rel, axes=-1, keepdims=true))
    edge_full = Concat(edge, r_mag, axis=-1)
    n_vec = rel ./ max(r_mag, 1e-12)
    n_u = Unsqueeze(n_vec, axis=3)
    # to_key_value, input degree 0
    r0 = RadialProfile(edge_full; cin=C0, cout=2 * cq, freq=2)
    r0_0 = r0[..., 0]
    r0_1 = r0[..., 1]
    n0_src = Expand(Unsqueeze(Reshape(node0, [B, L, C0]), axis=2), [B, L, L, C0])
    n0_src_u = Unsqueeze(n0_src, axis=3)
    s0 = Sum(r0_0 .* n0_src_u, axes=-1)
    v0 = Sum(r0_1 .* n0_src_u, axes=-1)
    kv0_s = Unsqueeze(y0 * s0, axis=-1)
    kv0_v = Unsqueeze(y0 * v0, axis=-1) .* n_u
    kv0 = Concat(kv0_s, kv0_v, axis=-1)
    # to_key_value, input degree 1
    r1 = RadialProfile(edge_full; cin=C1, cout=2 * cq, freq=4)
    n1_src = Expand(Unsqueeze(node1, axis=2), [B, L, L, C1, 3])
    n_ch = Expand(Unsqueeze(n_vec, axis=3), [B, L, L, C1, 3])
    dot_n = Sum(n1_src .* n_ch, axes=-1)
    r1_0 = r1[..., 0]
    r1_1 = r1[..., 1]
    r1_2 = r1[..., 2]
    r1_3 = r1[..., 3]
    kv1_s = Sum(r1_0 .* Unsqueeze(y0 * dot_n, axis=3), axes=-1, keepdims=true)
    cross_nv = Cross(n_ch, n1_src)
    quad = Unsqueeze(dot_n, axis=-1) .* n_ch - n1_src / 3.0
    kv1_v = c0 * Contract3(r1_1, n1_src) + c1 * Contract3(r1_2, cross_nv) + c2 * Contract3(r1_3, quad)
    kv1 = Concat(kv1_s, kv1_v, axis=-1)
    fused_kv = kv0 + kv1
    (value, key) = Split(fused_kv, (cq, cq), axis=3)
    # queries
    q_cat = Concat(SE3Linear(node0, out=cq), SE3Linear(node1, out=cq), axis=-1)
    q_h = Reshape(q_cat, [B, L, heads, hq])
    k_h = Reshape(key, [B, L, L, heads, hq])
    v_h = Reshape(value, [B, L, L, heads, cph, 4])
    q_dst = Expand(Unsqueeze(q_h, axis=1), [B, L, L, heads, hq])
    scores = Sum(k_h .* q_dst, axes=-1)
    scores = scores * (1 / sqrt(4.0 * cq))
    scores = Where(Unsqueeze(valid .> 0.5, axis=-1), scores, -1e9)
    attn = Softmax(scores, axis=1)
    attn = attn .* Unsqueeze(valid, axis=-1)
    weighted = Unsqueeze(Unsqueeze(attn, axis=-1), axis=-1) .* v_h
    pooled = Reshape(Sum(weighted, axes=1), [B, L, cq, 4])
    z0 = pooled[..., 0:1]
    z1 = pooled[..., 1:4]
    cat0 = Concat(z0, node0, axis=2)
    cat1 = Concat(z1, node1, axis=2)
    h0 = SE3Linear(cat0, out=channels)
    h1 = SE3Linear(cat1, out=channels)
    (h0, h1) = SE3Norm(h0, h1)
    # final ConvSE3, fused by output degree
    h0_i = Expand(Unsqueeze(h0, axis=2), [B, L, L, channels, 1])
    h1_i = Expand(Unsqueeze(h1, axis=2), [B, L, L, channels, 3])
    h0_s = Reshape(h0_i, [B, L, L, channels])
    n_chh = Expand(Unsqueeze(n_vec, axis=3), [B, L, L, channels, 3])
    dot_h = Sum(h1_i .* n_chh, axes=-1)
    ro0 = RadialProfile(edge_full; cin=channels, cout=l0_out, freq=2)
    ro0_0 = ro0[..., 0]
    ro0_1 = ro0[..., 1]
    out0_e = y0 * (Sum(ro0_0 .* Unsqueeze(h0_s, axis=3), axes=-1)
                   .+ Sum(ro0_1 .* Unsqueeze(dot_h, axis=3), axes=-1))
    ro1 = RadialProfile(edge_full; cin=channels, cout=l1_out, freq=4)
    ro1_0 = ro1[..., 0]
    ro1_1 = ro1[..., 1]
    ro1_2 = ro1[..., 2]
    ro1_3 = ro1[..., 3]
    cross_h = Cross(n_chh, h1_i)
    quad_h = Unsqueeze(dot_h, axis=-1) .* n_chh - h1_i / 3.0
    q0 = Sum(ro1_0 .* Unsqueeze(h0_s, axis=3), axes=-1)
    t0 = (y0 * Unsqueeze(q0, axis=-1)) .* n_u
    t1 = c0 * Contract3(ro1_1, h1_i)
    t2 = c1 * Contract3(ro1_2, cross_h)
    t3 = c2 * Contract3(ro1_3, quad_h)
    out1_e = t0 + t1 + t2 + t3
    self0 = Unsqueeze(Reshape(h0, [B, L, channels]) * kernel_self_0, axis=-1)
    self0_e = Expand(Unsqueeze(self0, axis=1), [B, L, L, l0_out, 1])
    self1 = Transpose(Transpose(h1) * kernel_self_1)
    self1_e = Expand(Unsqueeze(self1, axis=1), [B, L, L, l1_out, 3])
    out0_all = Unsqueeze(out0_e, axis=-1) + self0_e
    out1_all = out1_e + self1_e
    valid_u = Unsqueeze(Unsqueeze(valid, axis=-1), axis=-1)
    out0 = Squeeze(Sum(out0_all .* valid_u, axes=1), axis=-1)
    out1 = Sum(out1_all .* valid_u, axes=1)
    state_feat = out0
    offset = out1
}

layer SCPred(msa0: [B, L, C], state_feat: [B, L, D]; hidden: int = 128)
    -> (alpha: [B, L, 10, 2]) {
    """Side-chain and backbone torsion predictor (10 angles as cos/sin pairs)."""
    s0 = LayerNorm(msa0, eps=1e-5)
    si = LayerNorm(state_feat, eps=1e-5)
    h = Linear(s0, out=hidden) + Linear(si, out=hidden)
    # The reference applies in-place ReLU to the residual summand on both blocks
    h = ReLU(h)
    h = h + Linear(ReLU(Linear(h, out=hidden)), out=hidden)
    h = ReLU(h)
    h = h + Linear(ReLU(Linear(h, out=hidden)), out=hidden)
    y = Linear(ReLU(h), out=20)
    alpha = Reshape(y, [B, L, 10, 2])
}

layer Str2Str(msa: [B, S, L, C], pair: [B, L, L, P], R_in: [B, L, 3, 3],
              T_in: [B, L, 3], xyz: [B, L, 3, 3], state_feat: [B, L, l0_out],
              @dtype(:int64) idx: [B, L], motif_mask: [B, L];
              se3_channels: int, se3_heads: int, se3_div: int,
              l0_in: int, l0_out: int, edge: int, freeze_track_motif: bool,
              top_k: int = 0)
    -> (R_out: [B, L, 3, 3], T_out: [B, L, 3],
        state_out: [B, L, l0_out], alpha: [B, L, 10, 2]) {
    """
    Structure track: MSA row and structure state to SE(3) frame and torsion update.
    `top_k = 0` is the complete graph of the trunk blocks, `top_k > 0` the neighbor graph
    of the refiner: the `top_k` closest residues per row plus everything closer than
    `k_min` in the sequence.
    """
    let k_min = 32
    node = LayerNorm(msa[:, 0], eps=1e-5)
    pair_n = LayerNorm(pair, eps=1e-5)
    state_n = LayerNorm(state_feat, eps=1e-5)
    node = LayerNorm(Linear(Concat(node, state_n, axis=-1), out=l0_in), eps=1e-5)
    pair_e = LayerNorm(Linear(pair_n, out=edge), eps=1e-5)
    sep = Unsqueeze(idx, axis=1) .- Unsqueeze(idx, axis=2)
    neighbor = Unsqueeze(Where(Equal(sep, 1), 1.0,
                               Where(Equal(sep, -1), -1.0, 0.0)), axis=-1)
    ca = xyz[:, :, 1, :]
    rbf_feat = RBF(PairDist(ca, ca))
    pair_e = LayerNorm(Linear(Concat(pair_e, rbf_feat, neighbor, axis=-1), out=edge),
                       eps=1e-5)
    if top_k == 0 {
        valid = Where(Equal(sep, 0), 0.0, 1.0)
    } else {
        ramp = arange(L, step=1.0)
        off = 999.9 * Where(Equal(Unsqueeze(ramp, axis=1) .- Unsqueeze(ramp, axis=0), 0.0),
                            1.0, 0.0)
        sep_abs = Where(sep .< 0, 0 .- sep, sep) .+ zeros([1])
        # The reference sorts by distance plus the sequence separation scaled by 1e-6, which
        # decides ties, and lifts the diagonal out of both terms.
        rank = PairDist(ca, ca) .+ off .+ 1e-6 * (sep_abs .+ off)
        (kth, place) = TopK(rank; k=top_k, axis=-1, largest=false)
        valid = Where(Or(rank .<= kth[..., top_k - 1:top_k],
                         And(sep_abs .< 1.0 * k_min, off .< 0.5)), 1.0, 0.0)
    }
    rel = Unsqueeze(ca, axis=1) .- Unsqueeze(ca, axis=2)
    node0 = Reshape(node, [B, L, l0_in, 1])
    l1_feats = xyz .- Unsqueeze(ca, axis=2)
    (state_out, offset) = SE3Transformer(rel, node0, l1_feats, pair_e, valid;
                                         channels=se3_channels, heads=se3_heads,
                                         div=se3_div, l0_out, l1_out=2)
    if freeze_track_motif {
        keep = Unsqueeze(Unsqueeze(Where(motif_mask .> 0.5, 0.0, 1.0), axis=2), axis=-1)
        offset = offset .* keep
    } else {
        offset = offset * 1.0
    }
    delta_t = offset[:, :, 0, :] / 10.0
    rot_vec = offset[:, :, 1, :] / 100.0
    qnorm = sqrt(1.0 .+ Sum(rot_vec .* rot_vec, axes=-1))
    qa = 1.0 ./ qnorm
    qb = rot_vec[:, :, 0] ./ qnorm
    qc = rot_vec[:, :, 1] ./ qnorm
    qd = rot_vec[:, :, 2] ./ qnorm
    r00 = qa .* qa .+ qb .* qb .- qc .* qc .- qd .* qd
    r01 = (2 * qb) .* qc .- (2 * qa) .* qd
    r02 = (2 * qb) .* qd .+ (2 * qa) .* qc
    r10 = (2 * qb) .* qc .+ (2 * qa) .* qd
    r11 = qa .* qa .- qb .* qb .+ qc .* qc .- qd .* qd
    r12 = (2 * qc) .* qd .- (2 * qa) .* qb
    r20 = (2 * qb) .* qd .- (2 * qa) .* qc
    r21 = (2 * qc) .* qd .+ (2 * qa) .* qb
    r22 = qa .* qa .- qb .* qb .- qc .* qc .+ qd .* qd
    del_ri = Stack(Stack(r00, r01, r02, axis=-1),
                   Stack(r10, r11, r12, axis=-1),
                   Stack(r20, r21, r22, axis=-1), axis=2)
    R_out = del_ri * R_in
    T_out = delta_t + T_in
    alpha = SCPred(msa[:, 0], state_out)
}

layer IterBlock(msa: [B, S, L, C], pair: [B, L, L, P], R_in: [B, L, 3, 3],
                T_in: [B, L, 3], xyz: [B, L, 3, 3], state_feat: [B, L, l0_out],
                @dtype(:int64) idx: [B, L], motif_mask: [B, L];
                msa_heads: int, msa_hidden: int, pair_heads: int, pair_hidden: int,
                global_attn: bool, se3_channels: int, se3_heads: int, se3_div: int,
                l0_in: int, l0_out: int, edge: int, freeze_track_motif: bool)
    -> (msa_out: [B, S, L, C], pair_out: [B, L, L, P],
        R_out: [B, L, 3, 3], T_out: [B, L, 3], state_out: [B, L, l0_out],
        alpha: [B, L, 10, 2]) {
    """One three-track block: MSA, pair, structure updates in order."""
    rbf_feat = RBF(PairDist(xyz[:, :, 1, :], xyz[:, :, 1, :]))
    msa1 = MSAPairStr2MSA(msa, pair, rbf_feat, state_feat;
                          heads=msa_heads, hidden=msa_hidden, global_attn)
    pair1 = MSA2Pair(msa1, pair; mid=pair_hidden / 2, out=P)
    pair2 = PairStr2Pair(pair1, rbf_feat; heads=pair_heads, hidden=pair_hidden)
    (R_out, T_out, state_out, alpha) = Str2Str(msa1, pair2, R_in, T_in, xyz, state_feat, idx,
                                               motif_mask; se3_channels,
                                               se3_heads, se3_div,
                                               l0_in, l0_out, edge,
                                               freeze_track_motif)
    msa_out = msa1
    pair_out = pair2
}

layer LatentEmbed(msa: [B, N, L, 48], seq: [B, L, 22], @dtype(:int64) idx: [B, L];
                  d_msa: int, d_pair: int, d_state: int)
    -> (msa_out: [B, N, L, d_msa], pair: [B, L, L, d_pair],
        state_feat: [B, L, d_state]) {
    """Lazy MSA embedding: general MSA projection, one-hot sequence projections, positions."""
    param pos: [65, d_pair]
    h = Linear(msa, out=d_msa)
    q = Unsqueeze(Linear(seq, out=d_msa, use_bias=false), axis=1)
    msa_out = h .+ q
    left = Unsqueeze(Linear(seq, out=d_pair, use_bias=false), axis=1)
    right = Unsqueeze(Linear(seq, out=d_pair, use_bias=false), axis=2)
    sep = Unsqueeze(idx, axis=1) .- Unsqueeze(idx, axis=2)
    bin = min(max(sep .+ 32, 0), 64)
    pair = left .+ right .+ Gather(pos, bin, axis=0)
    state_feat = Linear(seq, out=d_state, use_bias=false)
}

layer FullEmbed(msa: [B, N, L, 25], seq: [B, L, 22]; d_msa: int)
    -> (y: [B, N, L, d_msa]) {
    """Extra MSA embedding from 25 input channels plus sequence embedding."""
    h = Linear(msa, out=d_msa)
    q = Unsqueeze(Linear(seq, out=d_msa, use_bias=false), axis=1)
    y = h .+ q
}

layer Recycle(seq: [B, L, 22], msa_prev: [B, L, C], pair_prev: [B, L, L, P],
              xyz: [B, L, 3, 3], state_prev: [B, L, D])
    -> (msa_out: [B, L, C], pair_out: [B, L, L, P], state_out: [B, L, D]) {
    """Recycling heads for MSA, pair and state from the previous cycle."""
    state_feat = LayerNorm(state_prev, eps=1e-5)
    left = Expand(Unsqueeze(state_feat, axis=2), [B, L, L, D])
    right = Expand(Unsqueeze(state_feat, axis=1), [B, L, L, D])
    atom_n = xyz[:, :, 0, :]
    ca = xyz[:, :, 1, :]
    c_at = xyz[:, :, 2, :]
    bvec = ca - atom_n
    cvec = c_at - ca
    cb = -0.58273431 * Cross(bvec, cvec) + 0.56802827 * bvec - 0.54067466 * cvec + ca
    dist = RBF(PairDist(cb, cb))
    proj = Linear(Concat(dist, left, right, axis=-1), out=P)
    pair_out = proj + LayerNorm(pair_prev, eps=1e-5)
    msa_out = LayerNorm(msa_prev, eps=1e-5)
    state_out = state_feat
}

layer TemplateEmbed(t1d: [B, T, L, 22], alpha_t: [B, T, L, 30],
                    xyz_t: [B, T, L, 3, 3], pair: [B, L, L, P], state_feat: [B, L, D];
                    n_block: int, heads: int, hidden: int, d_templ: int)
    -> (pair_out: [B, L, L, P], state_out: [B, L, D]) {
    """Template embedding: t2d features, template pair stack, torsion and pair attentions."""
    xyz_flat = Reshape(xyz_t, [B * T, L, 3, 3])
    t2d = Reshape(TemplateT2D(xyz_flat), [B, T, L, L, 44])
    left = Expand(Unsqueeze(t1d, axis=3), [B, T, L, L, 22])
    right = Expand(Unsqueeze(t1d, axis=2), [B, T, L, L, 22])
    templ = Linear(Concat(t2d, left, right, axis=-1), out=d_templ)
    ca_t = Reshape(xyz_t[:, :, :, 1, :], [B * T, L, 3])
    rbf_flat = RBF(PairDist(ca_t, ca_t))
    templ_flat = Reshape(templ, [B * T, L, L, d_templ])
    for i in 0:n_block {
        templ_flat = PairStr2Pair(templ_flat, rbf_flat; heads, hidden)
    }
    templ_flat = LayerNorm(templ_flat, eps=1e-5)
    templ = Reshape(templ_flat, [B, T, L, L, d_templ])
    t1d_cat = Concat(t1d, alpha_t, axis=-1)
    t1d_proj = Linear(ReLU(Linear(t1d_cat, out=d_templ)), out=d_templ)
    state_flat = Reshape(state_feat, [B * L, 1, D])
    t1d_flat = Rearrange(t1d_proj, [B, T, L, C], [(B, L), T, C])
    attn_state = TemplateAttention(state_flat, t1d_flat, t1d_flat;
                                   heads, hidden, out=D)
    attn_state = Reshape(attn_state, [B, L, D])
    state_out = state_feat + attn_state
    pair_flat = Reshape(pair, [B * L * L, 1, P])
    templ_flat2 = Rearrange(templ, [B, T, P1, P2, C], [(B, P1, P2), T, C])
    attn_pair = TemplateAttention(pair_flat, templ_flat2, templ_flat2;
                                  heads, hidden, out=P)
    attn_pair = Reshape(attn_pair, [B, L, L, P])
    pair_out = pair + attn_pair
}

layer FrameApply(xyz_in: [B, L, 3, 3], rot: [B, L, 3, 3], trans: [B, L, 3])
    -> (xyz: [B, L, 3, 3]) {
    """Apply per-residue rigid frames to centered backbone coordinates."""
    xyz = xyz_in * Transpose(rot) .+ Unsqueeze(trans, axis=2)
}

model RFdiffusion(msa_latent: [B, N_seq, L, 48], msa_full: [B, N_full, L, 25],
                  seq: [B, L, 22], xyz: [B, L, 3, 3], @dtype(:int64) idx: [B, L],
                  t1d: [B, T, L, 22], alpha_t: [B, T, L, 30],
                  xyz_t: [B, T, L, 3, 3], motif_mask: [B, L];
                  n_extra: int = 4, n_main: int = 32, n_ref: int = 4,
                  d_msa: int = 256, d_msa_full: int = 64, d_pair: int = 128,
                  d_templ: int = 64, n_head_msa: int = 8, n_head_pair: int = 4,
                  n_head_templ: int = 4, d_hidden: int = 32,
                  d_hidden_templ: int = 32, extra_msa_hidden: int = 8,
                  se3_channels: int = 32, se3_heads: int = 4, se3_div: int = 4,
                  l0_in: int = 8, l0_out: int = 8, edge_full: int = 32,
                  ref_l0_in: int = 64, ref_l0_out: int = 64, ref_edge: int = 64,
                  ref_top_k: int = 64, freeze_track_motif: bool = false)
    -> (ca: [B, L, 3], plddt: [B, L], torsions: [B, L, 10, 2]) {
    """
    RFdiffusion denoiser: RoseTTAFold-based three-track network predicting backbone
    coordinates and side-chain torsions for one diffusion step (simplified block).
    """
    assert n_ref > 0, "the refiner needs at least one iteration"
    (msa, pair, state_feat) = LatentEmbed(msa_latent, seq, idx;
                                          d_msa, d_pair, d_state=ref_l0_out)
    msa_full_e = FullEmbed(msa_full, seq; d_msa=d_msa_full)
    zero_msa = zeros_like(msa[:, 0])
    zero_pair = zeros_like(pair)
    zero_state = zeros_like(state_feat)
    (msa_rec, pair_rec, state_rec) = Recycle(seq, zero_msa, zero_pair, xyz, zero_state)
    row0 = Where(Equal(arange(N_seq, step=1.0), 0.0), 1.0, 0.0)
    msa = msa .+ Reshape(row0, [1, N_seq, 1, 1]) .* Unsqueeze(msa_rec, axis=1)
    pair = pair + pair_rec
    state_feat = state_feat + state_rec
    (pair, state_feat) = TemplateEmbed(t1d, alpha_t, xyz_t, pair, state_feat;
                                       n_block=2, heads=n_head_templ,
                                       hidden=d_hidden_templ, d_templ)
    ca_in = xyz[:, :, 1, :]
    t = ca_in
    xyz_in = xyz .- Unsqueeze(ca_in, axis=2)
    eye = Reshape(const(((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))),
                  [1, 1, 3, 3])
    rot = Expand(eye, [B, L, 3, 3])
    state_feat = Linear(state_feat, out=l0_out)
    for i in 0:n_extra {
        xyz_cur = FrameApply(xyz_in, rot, t)
        (msa_full_e, pair, rot, t, state_feat, alpha_blk) = IterBlock(
            msa_full_e, pair, rot, t, xyz_cur, state_feat, idx, motif_mask;
            msa_heads=n_head_msa, msa_hidden=extra_msa_hidden, pair_heads=n_head_pair,
            pair_hidden=d_hidden, global_attn=true, se3_channels,
            se3_heads, se3_div, l0_in, l0_out,
            edge=edge_full, freeze_track_motif)
    }
    for i in 0:n_main {
        xyz_cur = FrameApply(xyz_in, rot, t)
        (msa, pair, rot, t, state_feat, alpha_blk) = IterBlock(
            msa, pair, rot, t, xyz_cur, state_feat, idx, motif_mask;
            msa_heads=n_head_msa, msa_hidden=d_hidden, pair_heads=n_head_pair,
            pair_hidden=d_hidden, global_attn=false, se3_channels,
            se3_heads, se3_div, l0_in, l0_out,
            edge=edge_full, freeze_track_motif)
    }
    state_ref = Linear(state_feat, out=ref_l0_out)
    let refiner = Str2Str(; se3_channels, se3_heads,
                          se3_div, l0_in=ref_l0_in, l0_out=ref_l0_out,
                          edge=ref_edge, freeze_track_motif, top_k=ref_top_k)
    torsions = zeros([B, L, 10, 2])
    for i in 0:n_ref {
        xyz_cur = FrameApply(xyz_in, rot, t)
        (rot, t, state_ref, torsions) = refiner(msa, pair, rot, t, xyz_cur, state_ref,
                                                idx, motif_mask)
    }
    xyz_final = FrameApply(xyz_in, rot, t)
    ca = xyz_final[:, :, 1, :]
    logits = Linear(state_ref, out=50)
    bins = (arange(50, step=1.0) .+ 1.0) / 50.0
    plddt = Sum(Softmax(logits, axis=-1) .* bins, axes=-1)
}
```

- **Fidelity:** simplified. The block implements one forward pass of the released `Base_ckpt`
  RoseTTAFold denoiser: latent and extra MSA embeddings, first-pass recycle, template 2D/1D
  embedding, 4 extra blocks with global column attention, 32 main blocks with local column
  attention, `proj_state`/`proj_state2`, 4 shared refiner iterations on the top-64 neighbor graph,
  `SCPred` torsion prediction, Cα output and pLDDT expectation. Left out: diffusion sampler/noise
  schedule/self-conditioning input pipeline, symmetric resymmetrization, contig maps, auxiliary
  potentials, sequence design and filtering, dropout, timestep conditioning, the `c6d_pred`,
  `aa_pred` and `exp_pred` heads, full-atom/backbone oxygen coordinates and all-atom side chains.
  `Base_ckpt` defaults are used: `n_extra = 4`, `n_main = 32`, `n_ref = 4`, `d_msa = 256`,
  `d_msa_full = 64`, `d_pair = 128`, `d_templ = 64`, `n_head_msa = 8`, `n_head_pair = 4`,
  `n_head_templ = 4`, `d_hidden = 32`, `d_hidden_templ = 32`, `extra_msa_hidden = 8`, SE(3)
  full/topk widths as above, 2 template pair blocks, `d_t1d = 22`, `d_t2d = 44`, `d_tor = 30`, 50
  pLDDT bins and `T = 50` template/diffusion steps in the reference pipeline. Motif freezing is a
  hyper-parameter: `freeze_track_motif = false` as in the checkpoint config, so `motif_mask` has no
  effect unless it is turned on, exactly as in the reference.
- **Code findings:** the reference implementation has several literal behaviors reproduced by the
  block: `BiasedAxialAttention` swaps the first two pair axes before and after the row branch,
  scales keys by `1 / sqrt(L)`, scales queries by `1 / sqrt(hidden)`, applies softmax over axis
  `-2`, adds the head bias in the swapped layout and multiplies the output gate with the literal
  einsum layout; `SCPred` applies in-place `F.relu_` in both residual blocks, so the residual
  summand on the left is also replaced by `ReLU(h)` (the block reproduces this); `MSA2Pair` uses an
  outer product with `mid = d_hidden / 2` and divides the right projection by the number of MSA
  sequences; `TemplateT2D` uses the Cβ pseudo-atom formula, 37 distance bins, diagonal and distance
  `>= 20 Å` sentinel values `999.9`, a close-residue mask on the six orientation features and an
  all-ones mask plane; the latent pair relative-position index clamps `sep + 32` to `[0, 64]` into
  65 rows; and the SE(3) transformer is specialized to degrees 0 and 1 with the edge radial distance
  magnitude appended to the edge features, degree-1 basis contractions with constants
  `y0 = 0.28209479177387814`, `c0 = 0.16286750396763996`, `c1 = 0.19947114020071635`,
  `c2 = 0.34549414947133544`, two-group norm nonlinearity and a final edge-weighted sum over the
  graph, in which the per-edge self interaction is therefore counted once per incoming edge. The
  four constants are the Clebsch-Gordan contractions of the degree-1 bases in the unit direction and
  were recomputed from `e3nn`'s `wigner_3j` and `spherical_harmonics`: `y0 = 1 / (2 sqrt(pi))` for
  the (0, 0), (0, 1) and (1, 0) blocks, and `c0`, `c1`, `c2` for the (1, 1) blocks with frequencies
  `J = 0, 1, 2`, which contract to `c0 f`, `c1 (n × f)` and `c2 ((n · f) n - f / 3)`. The trunk's 36
  structure updates run on the complete graph without self edges (`top_k = 0` in the reference), the
  4 refiner iterations on the neighbor graph; the reference ranks neighbors by Cα distance plus the
  sequence separation scaled by `1e-6`, which only decides ties, and the block reproduces that
  ranking. Below 65 residues the reference's `torch.topk` returns every column, so its refiner graph
  then also carries the self edges that the equivariant basis leaves undefined; the block keeps the
  neighbor graph at every length.
- **Std ops:** `Stack`, `Rearrange`, `Unsqueeze`, `sqrt`, `Sum`, `arange`, `exp`, `atan2`, `Expand`,
  `Where`, `Equal`, `min`, `max`, `sin`, `cos`, `And`, `ones`, `Concat`, `Linear`, `ReLU`,
  `LayerNorm`, `Reshape`, `Transpose`, `Softmax`, `Sigmoid`, `zeros`, `Mean`, `GroupNorm`, `Split`,
  `Squeeze`, `TopK`, `Or`, `Gather`, `zeros_like`, `const`.
- **Local layers:** `Cross`, `Swap12`, `PairDist`, `RBF`, `Dihedral`, `TemplateT2D`, `FeedForward`,
  `TemplateAttention`, `BiasedAxialAttention`, `PairStr2Pair`, `MSARowAttentionWithBias`,
  `MSAColAttention`, `MSAColGlobalAttention`, `MSAPairStr2MSA`, `MSA2Pair`, `RadialProfile`,
  `SE3Linear`, `SE3Norm`, `Contract3`, `SE3Transformer`, `SCPred`, `Str2Str`, `IterBlock`,
  `LatentEmbed`, `FullEmbed`, `Recycle`, `TemplateEmbed` and `FrameApply`.
- **ONNX:** exports with `sinnd-onnx` at opset 23 / IR 11. The default full model exported with
  `--weights zeros` has 59,784,918 parameters, 29,201 nodes, 9 inputs (`msa_latent`, `msa_full`,
  `seq`, `xyz`, `idx`, `t1d`, `alpha_t`, `xyz_t`, `motif_mask`) and 3 outputs (`ca`, `plddt`,
  `torsions`). It raises four `W0004` warnings, one per refiner iteration: the integer residue
  separation is promoted to float to rank the neighbors.
- **Numeric check:** a reduced export (`n_extra = n_main = n_ref = 1`, `d_msa = 8`,
  `d_msa_full = 4`, `d_pair = 8`, `d_templ = 8`, `n_head_msa = n_head_pair = n_head_templ = 2`,
  `d_hidden = d_hidden_templ = 4`, `se3_channels = 8`, `se3_heads = 2`, `se3_div = 2`,
  `l0_in = l0_out = 8`, `edge_full = 8`, `ref_l0_in = ref_l0_out = 8`, `ref_edge = 8`,
  `ref_top_k = 4`) has 286,370 parameters and 3,063 nodes, and its 512 weight inputs map one to one
  onto the parameters of a transcription of the official modules, with the SE(3) bases built from
  `e3nn` instead of the block's closed forms. On random weights, onnxruntime and the transcription
  agree to float32 round-off in four settings: `L = 6` and `L = 40` (where the neighbor graph is
  sparse: 1,488 of 1,560 edges), `L = 40` with `freeze_track_motif` and a motif mask, and a deeper
  `n_extra = n_main = n_ref = 2` export. The largest differences over all four are `9.5e-7` on `ca`
  (largest coordinate 58.5), `2.4e-7` on `plddt` and `3.0e-8` on `torsions`.

## References

- **Paper:** Joseph L. Watson, David Juergens, Nathaniel R. Bennett, Brian L. Trippe, Jason Yim, et
  al., "De novo design of protein structure and function with RFdiffusion", Nature 620, 1089-1100
  (2023), <https://doi.org/10.1038/s41586-023-06415-8>.
- **Code:** <https://github.com/RosettaCommons/RFdiffusion> (BSD, covering the source and the
  released weights; free for both non-profit and for-profit use).
- **Preprint:** Joseph L. Watson, David Juergens, Nathaniel R. Bennett, Brian L. Trippe, Jason Yim,
  et al., "Broadly applicable and accurate protein design by integrating structure prediction
  networks and diffusion generative models", bioRxiv 2022.12.09.519842 (2022),
  <https://doi.org/10.1101/2022.12.09.519842>; its supplementary methods hold the training recipe
  and the loss definitions.
- **Reference implementation:** released checkpoints and inference scripts at
  <https://files.ipd.uw.edu/pub/RFdiffusion/> (including `Base_ckpt.pt`); documentation at
  <https://sites.google.com/omsf.io/rfdiffusion/overview>; Colab notebook at
  <https://colab.research.google.com/github/sokrypton/ColabDesign/blob/v1.1.1/rf/examples/diffusion.ipynb>.
- **Further reading:** Minkyung Baek et al., "Accurate prediction of protein structures and
  interactions using a three-track neural network", Science 373, 871-876 (2021),
  <https://doi.org/10.1126/science.abj8754>; Jue Wang et al., "Scaffolding protein functional sites
  using deep learning", Science 377, 387-394 (2022), <https://doi.org/10.1126/science.abn2100>;
  Justas Dauparas et al., "Robust deep learning based protein sequence design using ProteinMPNN",
  Science 378, 49-56 (2022), <https://doi.org/10.1126/science.add2187>.
