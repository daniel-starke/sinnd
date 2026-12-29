---
name: AlphaFold 3
aliases: [AlphaFold3, AF3]
authors: [Josh Abramson, Jonas Adler, Jack Dunger, Richard Evans, Tim Green, et al.]
organization: [Google DeepMind, Isomorphic Labs]
published: 2024-05-08
venue: Nature 2024
field: science
tags: [protein-structure-prediction, biomolecular-complexes, protein-ligand-docking, nucleic-acid-structure, diffusion, pairformer, atom-attention, attention, scientific-machine-learning, structural-biology]
parameters:
  AlphaFold 3 (sheet block, 48 Pairformer blocks): 355.2M
license: CC BY-NC-SA 4.0 (code), AlphaFold 3 Model Parameters Terms of Use (weights)
sinnd: simplified
---

# AlphaFold 3

AlphaFold 3 is a diffusion-based structure prediction network that predicts the joint atomic
structure of complexes containing proteins, nucleic acids, small molecules, ions and modified
residues from sequences, ligand SMILES and covalent bond information. It replaces AlphaFold 2's
Evoformer and residue-frame structure module with a pair/single Pairformer trunk and a
token-and-atom diffusion module, matching or surpassing specialized predictors across most
biomolecular interface types.

## Purpose and applications

AlphaFold 2 established accurate single-protein structure prediction, and AlphaFold-Multimer
extended it to protein complexes, but a general predictor had to handle arbitrary chemistry:
ligands, ions, nucleic acids, glycans and covalent modifications. AlphaFold 3 was built as a
single network for nearly all molecular types in the Protein Data Bank, without amino-acid-specific
torsion parametrizations or hand-written stereochemical losses. Its applications include
protein-ligand pose prediction and drug discovery, protein-nucleic acid and antibody-antigen
modelling, structure-based variant analysis and the AlphaFold Server for non-commercial academic
use. The open-source code and weights released after publication also serve as the base for
open replication efforts such as Boltz.

## Key innovations

- **Pairformer trunk:** the Evoformer's MSA processing is reduced to four light blocks with a
  pair-weighted averaging attention that only updates the pair representation; the 48-block
  Pairformer then operates on pair `[N, N, 128]` and single `[N, 384]` representations with
  triangle multiplication and attention, grid self-attention over pair rows and columns, and
  single attention biased by pair features. This lowers MSA compute and lets information pass
  through the pair representation.
- **All-atom diffusion module:** a diffusion denoiser replaces the frame-based structure module.
  A 3-block atom transformer encodes atoms into per-token activations with pair features, a
  24-block token transformer (six superblocks of four blocks, each with 16 heads) updates token
  features with pair bias, and a 3-block atom decoder maps back to per-atom coordinates. It
  predicts raw atom coordinates directly, so arbitrary ligands and modified residues need no
  residue-specific frames or torsion angles.
- **Conditioning and relative geometry:** atom metadata (reference positions, element, charge,
  atom-name characters), relative token/chain features and trunk embeddings condition the
  diffusion process; Fourier features of the noise level drive adaptive layer norm in every
  atom and token block. The diffusion process is multiscale: low noise levels refine local
  geometry, high noise levels sample global fold, and the network needs no rotational or
  translational equivariance by construction.
- **Local atom attention:** atoms are processed as a flat list cut into subsets of 32 query
  atoms, each attending to the 128 atoms of the window around it, so atom attention costs
  `N_atom · 128` instead of `N_atom²` and still spans several residues. The same layout carries
  the atom encoder of the input features, the encoder of the denoiser and its decoder.
- **Confidence and cross-distillation:** a confidence module (left out of the SiNND block)
  predicts pLDDT, PAE, PDE and resolved masks from a mini-rollout of the diffusion module, and
  cross-distillation from AlphaFold-Multimer predictions of disordered regions reduces the
  hallucination of compact structure in disordered segments.

## Architecture

Reference variant: the released inference network with 48 Pairformer blocks (pair channel 128,
single channel 384), an MSA module of 4 blocks (64 channels, 8 heads), a template module of
2 blocks, the atom encoder of the input features with 3 blocks, the diffusion module with
3 atom-encoder blocks, 24 token blocks in 6 super blocks of 4 (768 channels, 16 heads of 48
channels) and 3 atom-decoder blocks (atom channel 128, atom pair channel 16), and a 4-block
confidence module. Tokens are polymer residues, ligands or single atoms. The trunk runs eleven
times (ten recycles) and the structure comes from 200 denoising steps. The SiNND block keeps the
trunk with its recycles, the whole denoising loop and the distogram head; templates, the
confidence module and the five samples per seed are left out.

The token inputs are `target_feat [N, 63]` (31 one-hot token types, the 31-channel MSA profile
and the mean deletion count), `msa_feat [S, N, 34]`, the integer indices `residue_index`,
`token_index`, `asym_id`, `entity_id` and `sym_id`, the masks `seq_mask [N]` and `msa_mask
[S, N]` and the bond matrix `token_bonds [N, N]`. The atoms are a flat list of `M` atoms padded
to a multiple of 32: `ref_pos [M, 3]`, `ref_mask [M]`, `ref_element [M, 128]`, `ref_charge [M]`,
`ref_atom_name_chars [M, 4, 64]`, `atom_mask [M]`, `ref_space_uid [M]` and `atom_token [M]`, the
token each atom belongs to. The subsets are formed by reshaping the flat list to `[M / 32, 32]`
queries; the keys of a subset are the 128 atoms starting at `clip(32 s - 48, 0, M - 128)`, which
is the window `|l - c| < 16`, `|m - c| < 64` around the subset centre `c` of the paper.

The atom encoder of the input features embeds the reference conformer (position, mask, element,
`arcsinh` of the charge, four one-hot characters of the atom name) and the atom pairs (offsets
and inverse squared distances of atoms in the same reference space, plus a three-layer MLP),
runs three cross-attention blocks and averages the atoms of each token into 384 channels. The
result is concatenated with `target_feat` to `s_inputs [N, 447]`. Relative features one-hot
encode clipped `residue_index` and `token_index` differences inside a chain, entity identity and
clipped `sym_id` differences inside an entity, together 139 channels.

Every trunk pass builds the pair representation from two projections of `s_inputs`, the
layer-normed pair representation of the previous pass, the relative features and the bonds, runs
four MSA blocks (outer product mean, MSA attention whose weights come from the pair
representation alone, transition, triangle multiplication, grid attention, pair transition) and
keeps only the pair representation, then forms the single representation from `s_inputs` and the
previous pass and runs 48 Pairformer blocks (outgoing and incoming triangle multiplication,
row-wise and column-wise grid attention, pair transition, pair-biased single attention and
single transition).

A denoising step conditions on the trunk: the pair representation with the relative features and
the single representation with `s_inputs` and the Fourier embedding of `¼ log(t / σ_data)`, each
projected and refined by two transitions. The atom encoder adds the trunk conditioning of each
atom's token and the noisy positions scaled by `1 / sqrt(t² + σ_data²)`, pools the atoms into
768-channel tokens, the token transformer runs its 24 conditioned blocks, and the atom decoder
broadcasts the tokens back to the atoms, adds the encoder's skip connection and predicts a
position update. Noisy positions and update are combined with the preconditioning weights
`σ_data² / (t² + σ_data²)` and `t σ_data / sqrt(t² + σ_data²)` of EDM.

The sampler draws the start from `σ_data · 160` times standard normal noise and walks the
schedule `σ_data (s_max^(1/7) + t (s_min^(1/7) - s_max^(1/7)))^7` with `s_max = 160`,
`s_min = 4·10⁻⁴` and `t = i / 200`. Every step centres the atoms and applies a random rotation
and translation, adds noise of `1.003 sqrt(t̂² - t_prev²)` with the churn `t̂ = t_prev (1 + γ)`,
`γ = 0.8` above the noise level 1, denoises, and takes an Euler step of `1.5 (t - t̂)` along
`(x_noisy - x_denoised) / t̂`.

| Stage | Operation | Output shape |
|---|---|---|
| Token input | token features, MSA, masks, bonds | `target_feat [N, 63]`, `msa_feat [S, N, 34]`, `token_bonds [N, N]` |
| Atom input | flat reference conformer and the token of every atom | `ref_pos [M, 3]`, `ref_element [M, 128]`, `atom_token [M]` |
| Atom encoder (input) | atom metadata, pair conditioning of 32 queries against 128 keys, 3 cross-attention blocks, mean over the atoms of a token | `atom_tokens [N, 384]`, `s_inputs [N, 447]` |
| Relative features | 66 position + 66 token + 1 entity + 6 chain one-hot bins | `rel [N, N, 139]` |
| Trunk pass ×11 | pair from `s_inputs`, previous pair, relative features and bonds; 4 MSA blocks; single from `s_inputs` and previous single; 48 Pairformer blocks | `pair [N, N, 128]`, `single [N, 384]` |
| Diffusion conditioning | pair `128 + 139` and single `384 + 447` projections with two transitions each, 256-channel Fourier noise embedding | `pair_cond [N, N, 128]`, `single_cond [N, 384]` |
| Atom encoder (denoiser) | trunk conditioning per atom, scaled noisy positions, 3 cross-attention blocks, pooling to tokens | `token_act [N, 768]`, skip and conditioning of the subsets |
| Token transformer | 24 conditioned blocks in 6 super blocks of 4, 16 heads, pair logits per super block | `act [N, 768]` |
| Atom decoder | tokens back to atoms, 3 cross-attention blocks, layer norm, linear `128 -> 3` | `upd [M, 3]` |
| Denoising step | preconditioned combination of noisy positions and update | `x [M, 3]` |
| Sampler ×200 | augmentation, noise of the schedule, denoising step, Euler step | `positions [M, 3]` |
| Distogram head | symmetrized linear `128 -> 64`, softmax, sum of the 19 bins up to 8 Å | `distogram [N, N, 64]`, `contact_probs [N, N]` |

The SiNND block has 355,170,714 parameters: the token transformer of the diffusion module
198,340,736, the 48 Pairformer blocks 147,400,704 (3,070,848 each), the 4 MSA blocks 3,033,088
(758,272 each), the diffusion conditioning 2,421,066, the atom encoder of the denoiser 1,092,896
and its decoder 1,036,368, the atom encoder of the input features 1,041,440 including the
embedding of the reference conformer, the trunk initialization 499,648 (the two projections of
`s_inputs` into the MSA, 30,784, included), the distogram head 8,192 and the 512 Fourier
constants. Hand counts from the official code give the same figures for the modules the block
contains, for instance 3,070,848 for a Pairformer block. The released weights are not public, so
no checkpoint comparison is possible; the official model holds in addition the confidence module,
the template module and the unused pair projections of the per-atom conditioning.

## Features

- **Inputs:** protein, DNA and RNA sequences, ligand SMILES, ions, glycans, covalent bonds and
  modifications; MSAs and optional templates from genetic and template search; atom reference
  positions and names from CCD components. The SiNND block takes precomputed features and does
  not run MSA or template searches.
- **Unified chemistry:** tokens are residues or atoms, so ligands and modified residues need no
  special parametrization; the atoms of all tokens form one flat list, and a token gets as many
  atoms as its component has.
- **Outputs:** raw coordinates `[M, 3]`, a 64-bin distogram and contact probabilities; the full
  model also predicts pLDDT, PAE, PDE and experimentally-resolved probabilities and ranks
  multiple seeds and diffusion samples by a confidence score.
- **Compute:** pair operations and token attention scale as `N²`, atom attention as
  `M · 128`. The trunk runs eleven times and the diffusion module 200 times per sample, which is
  why inference is dominated by the diffusion module for small complexes and by the trunk for
  large ones. The paper predicts complexes up to 7,663 residues (the human 40S ribosomal
  subunit).
- **Inference:** no batch normalization or dropout; the released code runs ten trunk recycles,
  200 denoising steps, five diffusion samples per seed and five seeds, and ranks them by
  confidence. The SiNND block runs the recycles and the 200 steps of one sample.
- **Checkpoints and licensing:** the official code is CC BY-NC-SA 4.0 and the model parameters
  are under the AlphaFold 3 Model Parameters Terms of Use (non-commercial, request required);
  the hosted AlphaFold Server restricts ligands and covalent modifications. Boltz-1 and Boltz-2
  are open reimplementations.

## Compute and data

- **Training data:** PDB structures released before 30 September 2021, filtered for quality and
  cluster-sampled; distillation sets of AlphaFold 2 predictions of MGnify sequences
  (41,000,000 structures), AlphaFold-Multimer v2.3 predictions of disordered PDB proteins
  (25,000), RNA predictions of Rfam clusters (65,000) and transcription-factor DNA sets. Crops
  are made in tokens with contiguous, spatial and spatial-interface strategies.
- **Training cost:** four stages on 256 A100 GPUs with a batch size of 256: initial training at
  384-token crops (10 days, 20M samples), fine-tuning at 640 tokens (3 days, 1.5M samples) and
  768 tokens (5 days, 1.5M samples), and a final stage that trains only the PAE head (2 days,
  1.8M samples). The diffusion batch size is 48 in initial training and 32 afterwards; Adam with
  a base learning rate of `1.8e-3`.
- **Inference cost:** the supplement reports, for ten trunk recycles on 16 A100 GPUs, 22 seconds
  for 1,024 tokens, 71 for 2,048, 126 for 3,072, 228 for 4,096 and 347 for 5,120 (GPU time only,
  without MSA construction and compilation).
- **Results:** on the 428-target PoseBusters benchmark (version 1; for it a model with a training
  cutoff of 30 September 2019 was trained), AlphaFold 3 exceeds Vina, which is given the pocket,
  without any structural input (Fisher's exact test, `P = 2.27e-13`) and RoseTTAFold All-Atom
  (`P = 4.45e-25`). On the recent PDB evaluation set (entries released between 1 May 2022 and
  12 January 2023) protein monomer LDDT and protein-protein and antibody DockQ > 0.23 success
  improve over AlphaFold-Multimer v2.3, and protein-nucleic acid and RNA accuracy exceeds
  RoseTTAFold2NA; on CASP15 RNA it exceeds AIchemy_RNA2 but stays below the best
  human-expert-aided submission. Success for multi-residue glycans is 42.1% (n = 131 clusters)
  and for single-residue glycans 46.1% (n = 167).

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| AlphaFold-Multimer | 2022 | AlphaFold 2 architecture adapted to protein-protein complexes; no ligands or nucleic acids | — |
| RoseTTAFold All-Atom | 2024 | concurrent generalized model with all-atom input representation; lower ligand accuracy on PoseBusters | — |
| Boltz-1 | 2024 | open-source reproduction of AlphaFold 3's architecture and training pipeline | — |
| Boltz-2 | 2025 | Boltz-1 plus a binding-affinity prediction module for protein-ligand pairs | — |

## Lineage

- **Predecessors:** [AlphaFold 2](alphafold-2.md), AlphaFold-Multimer.
- **Successors:** Boltz-1, Boltz-2, RoseTTAFold All-Atom.

## Strengths and weaknesses

### Strengths

- One network covers proteins, nucleic acids, ligands, ions, glycans and covalent modifications,
  with better protein-ligand and protein-nucleic acid accuracy than specialized predictors.
- Raw-coordinate diffusion removes amino-acid-specific frames, torsion angles and stereochemical
  violation losses, so the same architecture extends to arbitrary chemical components.
- The Pairformer trunk is simpler than the Evoformer while keeping 48 blocks, and the
  confidence head tracks atom-level and interface errors well.

### Weaknesses

- Diffusion sampling does not always preserve chirality; multiple seeds or samples and ranking
  are needed for the best geometry.
- Spurious structure order can appear in disordered regions (hallucination), mitigated but not
  removed by AlphaFold-Multimer cross-distillation and ranking.
- Clashes remain in large protein-nucleic acid complexes, predictions are static structures
  rather than solution ensembles, and shallow MSAs still lower accuracy.
- The official weights are non-commercial, and inference with many seeds or diffusion steps is
  expensive.

## SiNND

```sinnd
import std.nn

layer Normalize(x: [S...]; eps: float = 1e-5) -> (y: [S...]) {
    """Layer normalization without scale and offset (`create_scale/offset = False`)."""
    mean = Mean(x, axes=-1, keepdims=true)
    diff = x .- mean
    y = diff ./ sqrt(Mean(diff .* diff, axes=-1, keepdims=true) .+ eps)
}

layer LayerNormScale(x: [S...]; dim: int, eps: float = 1e-5) -> (y: [S...]) {
    """Layer normalization with a scale but no offset (`create_offset = False`)."""
    param scale: [dim]
    y = Normalize(x; eps) .* scale
}

layer PlainTransition(x: [S...]; dim: int, factor: int = 4) -> (y: [S...]) {
    """Transition block: layer norm, a SwiGLU with `factor * dim` hidden units, projection."""
    let inter = factor * dim
    h = Linear(LayerNorm(x), out=2 * inter, use_bias=false)
    a = h[..., 0:inter]
    b = h[..., inter:2 * inter]
    y = Linear(SiLU(a) .* b, out=dim, use_bias=false)
}

layer AdaLayerNorm(x: [B..., dim], ctx: [B..., cond_dim];
                   dim: int = 128, cond_dim: int = 128, eps: float = 1e-5)
    -> (y: [B..., dim]) {
    """Adaptive layer norm of DiT: scale and offset come from the conditioning."""
    xn = Normalize(x; eps)
    cn = LayerNormScale(ctx; dim=cond_dim, eps)
    scale = Linear(cn, out=dim)
    bias = Linear(cn, out=dim, use_bias=false)
    y = Sigmoid(scale) .* xn .+ bias
}

layer ConditionedTransition(x: [B..., dim], ctx: [B..., cond_dim];
                            dim: int = 128, cond_dim: int = 128, factor: int = 2)
    -> (y: [B..., dim]) {
    """Transition with adaptive layer norm and the AdaLN-zero output gate."""
    let inter = factor * dim
    h = Linear(AdaLayerNorm(x, ctx; dim, cond_dim), out=2 * inter, use_bias=false)
    a = h[..., 0:inter]
    b = h[..., inter:2 * inter]
    c = Linear(SiLU(a) .* b, out=dim, use_bias=false)
    y = c .* Sigmoid(Linear(ctx, out=dim))
}

layer AtomMeta(ref_pos: [M, 3], ref_mask: [M], ref_element: [M, 128], ref_charge: [M],
               ref_atom_name_chars: [M, 4, 64]; atom_c: int = 128) -> (c: [M, atom_c]) {
    """
    Per-atom conditioning from the reference conformer: position, mask, element one-hot,
    `arcsinh` of the charge and the four one-hot characters of the atom name.
    """
    charge = log(ref_charge .+ sqrt(ref_charge .* ref_charge .+ 1.0))
    feats = Concat(ref_pos, Unsqueeze(ref_mask, axis=-1), ref_element,
                   Unsqueeze(charge, axis=-1), Reshape(ref_atom_name_chars, [M, 256]),
                   axis=-1)
    c = Linear(feats, out=atom_c, use_bias=false) .* Unsqueeze(ref_mask, axis=-1)
}

layer AtomPairCond(q_cond: [S, Q, atom_c], k_cond: [S, K, atom_c], pos_q: [S, Q, 3],
                   pos_k: [S, K, 3], @dtype(:int64) uid_q: [S, Q],
                   @dtype(:int64) uid_k: [S, K], trunk_add: [S, Q, K, atom_pair_c];
                   atom_c: int = 128, atom_pair_c: int = 16)
    -> (p: [S, Q, K, atom_pair_c]) {
    """
    Pair conditioning of one subset of query atoms against its key atoms: projections of the
    single conditioning, the offset and inverse squared distance of atoms of the same reference
    space, the validity flag itself, and a three-layer MLP on top.
    """
    row = Linear(ReLU(q_cond), out=atom_pair_c, use_bias=false)
    col = Linear(ReLU(k_cond), out=atom_pair_c, use_bias=false)
    p = Unsqueeze(row, axis=2) .+ Unsqueeze(col, axis=1) .+ trunk_add
    offsets = Unsqueeze(pos_q, axis=2) .- Unsqueeze(pos_k, axis=1)
    valid = Where(Unsqueeze(uid_q, axis=2) .== Unsqueeze(uid_k, axis=1), 1.0, 0.0)
    inv = 1.0 ./ (1.0 .+ Sum(offsets .* offsets, axes=-1))
    p = p .+ Linear(offsets, out=atom_pair_c, use_bias=false) .* Unsqueeze(valid, axis=-1)
    p = p .+ Linear(Unsqueeze(inv, axis=-1), out=atom_pair_c, use_bias=false) .*
        Unsqueeze(valid, axis=-1)
    p = p .+ Linear(Unsqueeze(valid, axis=-1), out=atom_pair_c, use_bias=false)
    h = Linear(ReLU(p), out=atom_pair_c, use_bias=false)
    h = Linear(ReLU(h), out=atom_pair_c, use_bias=false)
    p = p .+ Linear(ReLU(h), out=atom_pair_c, use_bias=false)
}

layer AtomCrossAttention(q_act: [S, Q, atom_c], k_act: [S, K, atom_c],
                         q_cond: [S, Q, atom_c], k_cond: [S, K, atom_c],
                         logits: [S, heads, Q, K], bias: [S, 1, Q, K];
                         atom_c: int = 128, heads: int = 4) -> (y: [S, Q, atom_c]) {
    """Cross attention of the query atoms of a subset to its key atoms."""
    let d = atom_c / heads
    xq = AdaLayerNorm(q_act, q_cond; dim=atom_c, cond_dim=atom_c)
    xk = AdaLayerNorm(k_act, k_cond; dim=atom_c, cond_dim=atom_c)
    qh = Rearrange(Linear(xq, out=atom_c), [S1, Q1, (heads, d)], [S1, heads, Q1, d])
    kh = Rearrange(Linear(xk, out=atom_c, use_bias=false), [S1, K1, (heads, d)],
                   [S1, heads, K1, d])
    vh = Rearrange(Linear(xk, out=atom_c, use_bias=false), [S1, K1, (heads, d)],
                   [S1, heads, K1, d])
    attn = Softmax((qh * kh') * (1 / sqrt(d)) .+ bias .+ logits, axis=-1)
    o = Rearrange(attn * vh, [S1, heads, Q1, d], [S1, Q1, (heads, d)])
    gate = Sigmoid(Linear(xq, out=atom_c, use_bias=false))
    h = Linear(o .* gate, out=atom_c, use_bias=false)
    y = h .* Sigmoid(Linear(q_cond, out=atom_c))
}

layer AtomTransformer(q: [S, Q, atom_c], q_cond: [S, Q, atom_c], k_cond: [S, K, atom_c],
                      pair: [S, Q, K, atom_pair_c], q_mask: [S, Q], k_mask: [S, K],
                      @dtype(:int64) key_index: [S, K];
                      atom_c: int = 128, atom_pair_c: int = 16, blocks: int = 3,
                      heads: int = 4) -> (y: [S, Q, atom_c]) {
    """
    Three blocks of cross attention between the 32 query atoms of a subset and its 128 key
    atoms, with the pair logits of all blocks computed once. The keys of every block are
    gathered from the updated queries. A padded query attends to the padded keys with a bias of
    `+1e9`, as in the official code, while a real query is not masked at all.
    """
    p_logits = Rearrange(Linear(LayerNormScale(pair; dim=atom_pair_c), out=blocks * heads,
                                use_bias=false),
                         [S1, Q1, K1, (blocks, heads)], [blocks, S1, heads, Q1, K1])
    bias = 1e9 * Unsqueeze(Unsqueeze(q_mask .- 1.0, axis=1), axis=-1) .*
        Unsqueeze(Unsqueeze(k_mask .- 1.0, axis=1), axis=2)
    for b in 0:blocks {
        k_act = Gather(Reshape(q, [_, atom_c]), key_index)
        q = q .+ AtomCrossAttention(q, k_act, q_cond, k_cond, p_logits[b], bias; atom_c, heads)
        q = q .+ ConditionedTransition(q, q_cond; dim=atom_c, cond_dim=atom_c, factor=2)
    }
    y = q
}

layer AtomsToTokens(x: [S, Q, C], mask: [S, Q], @dtype(:int64) atom_token: [S, Q];
                    tokens: int, C: int) -> (y: [tokens, C]) {
    """Masked mean of `ReLU(x)` over the atoms of each token (`queries_to_token_atoms`)."""
    flat = Reshape(ReLU(x), [_, C]) .* Reshape(Unsqueeze(mask, axis=-1), [_, 1])
    index = Reshape(atom_token, [_])
    sums = SegmentReduce(flat, index; size=tokens)
    counts = SegmentReduce(Reshape(mask, [_]), index; size=tokens)
    y = sums ./ (Unsqueeze(counts, axis=-1) .+ 1e-10)
}

layer InputAtomEncoder(c: [M, atom_c], ref_pos: [M, 3], atom_mask: [M],
                       @dtype(:int64) ref_space_uid: [M], @dtype(:int64) atom_token: [M],
                       @dtype(:int64) key_index: [S, keys];
                       tokens: int, queries: int = 32, keys: int = 128, atom_c: int = 128,
                       atom_pair_c: int = 16, token_c: int = 384, blocks: int = 3,
                       heads: int = 4) -> (y: [tokens, token_c]) {
    """
    Atom encoder of the input features (`evoformer_conditioning`): the per-atom conditioning is
    the only activation, and the per-token result becomes part of `s_inputs`.
    """
    q_cond = Reshape(c, [_, queries, atom_c])
    k_cond = Gather(c, key_index)
    q_mask = Reshape(atom_mask, [_, queries])
    k_mask = Gather(atom_mask, key_index)
    pos_q = Reshape(ref_pos, [_, queries, 3])
    pos_k = Gather(ref_pos, key_index)
    uid_q = Reshape(ref_space_uid, [_, queries])
    uid_k = Gather(ref_space_uid, key_index)
    p = AtomPairCond(q_cond, k_cond, pos_q, pos_k, uid_q, uid_k,
                     zeros(shape=[size(key_index, 0), queries, keys, atom_pair_c]);
                     atom_c, atom_pair_c)
    q = AtomTransformer(q_cond, q_cond, k_cond, p, q_mask, k_mask, key_index;
                        atom_c, atom_pair_c, blocks, heads)
    q = q .* Unsqueeze(q_mask, axis=-1)
    y = AtomsToTokens(Linear(q, out=token_c, use_bias=false), q_mask,
                      Reshape(atom_token, [_, queries]); tokens, C=token_c)
}

layer DiffusionAtomEncoder(c: [M, atom_c], ref_pos: [M, 3], atom_mask: [M],
                           @dtype(:int64) ref_space_uid: [M],
                           @dtype(:int64) atom_token: [M],
                           @dtype(:int64) key_index: [S, keys],
                           @dtype(:int64) pair_index: [S, queries, keys],
                           trunk_single: [tokens, seq_c], trunk_pair: [tokens, tokens, pair_c],
                           positions_noisy: [M, 3], noise_level: [1];
                           tokens: int, queries: int = 32, keys: int = 128,
                           atom_c: int = 128, atom_pair_c: int = 16, token_c: int = 768,
                           seq_c: int = 384, pair_c: int = 128, blocks: int = 3,
                           heads: int = 4, sigma_data: float = 16.0)
    -> (token_act: [tokens, token_c], skip: [S, queries, atom_c],
        q_cond: [S, queries, atom_c], k_cond: [S, keys, atom_c],
        pair_cond: [S, queries, keys, atom_pair_c], q_mask: [S, queries]) {
    """
    Atom encoder of the denoiser: the per-atom conditioning plus the trunk conditioning of the
    atom's token, and the noisy positions scaled by `1 / sqrt(t² + σ_data²)` as the activation.
    """
    single = c .+ Gather(Linear(LayerNormScale(trunk_single; dim=seq_c), out=atom_c,
                                use_bias=false), atom_token)
    q_cond = Reshape(single, [_, queries, atom_c])
    k_cond = Gather(single, key_index)
    q_mask = Reshape(atom_mask, [_, queries])
    k_mask = Gather(atom_mask, key_index)
    pos_q = Reshape(ref_pos, [_, queries, 3])
    pos_k = Gather(ref_pos, key_index)
    uid_q = Reshape(ref_space_uid, [_, queries])
    uid_k = Gather(ref_space_uid, key_index)
    tp = Linear(LayerNormScale(trunk_pair; dim=pair_c), out=atom_pair_c, use_bias=false)
    pair_cond = AtomPairCond(q_cond, k_cond, pos_q, pos_k, uid_q, uid_k,
                             Gather(Reshape(tp, [_, atom_pair_c]), pair_index);
                             atom_c, atom_pair_c)
    scaled = (positions_noisy .* Unsqueeze(atom_mask, axis=-1)) ./
        sqrt(noise_level .* noise_level .+ sigma_data * sigma_data)
    act = Reshape(Linear(scaled, out=atom_c, use_bias=false), [_, queries, atom_c]) .*
        Unsqueeze(q_mask, axis=-1) .+ q_cond
    q = AtomTransformer(act, q_cond, k_cond, pair_cond, q_mask, k_mask, key_index;
                        atom_c, atom_pair_c, blocks, heads)
    skip = q .* Unsqueeze(q_mask, axis=-1)
    token_act = AtomsToTokens(Linear(skip, out=token_c, use_bias=false), q_mask,
                              Reshape(atom_token, [_, queries]); tokens, C=token_c)
}

layer AtomDecoder(token_act: [tokens, token_c], skip: [S, queries, atom_c],
                  q_cond: [S, queries, atom_c], k_cond: [S, keys, atom_c],
                  pair_cond: [S, queries, keys, atom_pair_c], q_mask: [S, queries],
                  @dtype(:int64) key_index: [S, keys], @dtype(:int64) atom_token: [M];
                  queries: int = 32, keys: int = 128, token_c: int = 768,
                  atom_c: int = 128, atom_pair_c: int = 16, blocks: int = 3,
                  heads: int = 4) -> (y: [M, 3]) {
    """Broadcasts the token result back to its atoms and predicts the position update."""
    t = Gather(Linear(token_act, out=atom_c, use_bias=false), atom_token)
    q = (Reshape(t, [_, queries, atom_c]) .+ skip) .* Unsqueeze(q_mask, axis=-1)
    k_mask = Gather(Reshape(q_mask, [_]), key_index)
    q = AtomTransformer(q, q_cond, k_cond, pair_cond, q_mask, k_mask, key_index;
                        atom_c, atom_pair_c, blocks, heads)
    q = LayerNormScale(q .* Unsqueeze(q_mask, axis=-1); dim=atom_c)
    y = Reshape(Linear(q, out=3, use_bias=false), [_, 3])
}

layer RelativeFeatures(@dtype(:int64) residue_index: [N], @dtype(:int64) token_index: [N],
                       @dtype(:int64) asym_id: [N], @dtype(:int64) entity_id: [N],
                       @dtype(:int64) sym_id: [N];
                       rmax: int = 32, smax: int = 2) -> (y: [N, N, 139]) {
    """
    Relative encoding (`create_relative_encoding`): clipped residue and token distance within a
    chain, same-entity flag and clipped chain distance within an entity, each one-hot with an
    extra bin for pairs that fall outside.
    """
    let bins = 2 * rmax + 2
    let chain_bins = 2 * smax + 2
    asym_same = Unsqueeze(asym_id, axis=1) .== Unsqueeze(asym_id, axis=0)
    res_same = Unsqueeze(residue_index, axis=1) .== Unsqueeze(residue_index, axis=0)
    res_diff = Unsqueeze(residue_index, axis=1) .- Unsqueeze(residue_index, axis=0)
    pos_clip = min(max(res_diff .+ rmax, 0), 2 * rmax)
    rel_pos = Where(Unsqueeze(Where(asym_same, pos_clip, 2 * rmax + 1), axis=-1) .==
                    arange(stop=bins), 1.0, 0.0)
    token_diff = Unsqueeze(token_index, axis=1) .- Unsqueeze(token_index, axis=0)
    token_clip = min(max(token_diff .+ rmax, 0), 2 * rmax)
    rel_token = Where(Unsqueeze(Where(asym_same .& res_same, token_clip, 2 * rmax + 1),
                                axis=-1) .== arange(stop=bins), 1.0, 0.0)
    entity_same = Unsqueeze(entity_id, axis=1) .== Unsqueeze(entity_id, axis=0)
    rel_entity = Unsqueeze(Where(entity_same, 1.0, 0.0), axis=-1)
    sym_diff = Unsqueeze(sym_id, axis=1) .- Unsqueeze(sym_id, axis=0)
    chain_clip = min(max(sym_diff .+ smax, 0), 2 * smax)
    rel_chain = Where(Unsqueeze(Where(entity_same, chain_clip, 2 * smax + 1), axis=-1) .==
                      arange(stop=chain_bins), 1.0, 0.0)
    y = Concat(rel_pos, rel_token, rel_entity, rel_chain, axis=-1)
}

layer OuterProductMean(msa: [S, N, msa_c], mask: [S, N];
                       msa_c: int = 64, mid: int = 32, pair_c: int = 128)
    -> (y: [N, N, pair_c]) {
    """Masked mean outer product of two projections of the MSA, as in AlphaFold 2."""
    h = LayerNorm(msa)
    ml = Unsqueeze(mask, axis=-1) .* Linear(h, out=mid, use_bias=false)
    mr = Unsqueeze(mask, axis=-1) .* Linear(h, out=mid, use_bias=false)
    left = Rearrange(ml, [S, N, mid], [(mid, N), S])
    right = Rearrange(mr, [S, N, mid], [S, (mid, N)])
    prod = left * right
    let C1 = mid
    let C2 = mid
    cube = Reshape(prod, [C1, N, C2, N])
    flat = Rearrange(cube, [C1, I, C2, J], [I, J, (C1, C2)])
    norm = Transpose(mask) * mask
    y = Linear(flat, out=pair_c) ./ (Unsqueeze(norm, axis=-1) .+ 1e-3)
}

layer TriangleMultiplication(pair: [N, N, pair_c], mask: [N, N];
                             pair_c: int = 128, incoming: bool = false)
    -> (y: [N, N, pair_c]) {
    """
    Gated triangle multiplication. Projection and gate are one `2 * C` layer each, read as
    `(C, 2)`: the two halves of a channel, not the two halves of the vector.
    """
    let C = pair_c
    let two = 2
    x = LayerNorm(pair)
    proj = Linear(x, out=2 * C, use_bias=false)
    gate = Linear(x, out=2 * C, use_bias=false)
    p = Rearrange(proj .* Sigmoid(gate) .* Unsqueeze(mask, axis=-1), [I, J, (C, two)],
                  [I, J, C, two])
    a = p[:, :, :, 0]
    b = p[:, :, :, 1]
    if incoming {
        prod = Rearrange(a, [K, J, C], [C, J, K]) * Rearrange(b, [K, I, C], [C, K, I])
        y0 = Rearrange(prod, [C, J, I], [I, J, C])
    } else {
        prod = Rearrange(a, [I, K, C], [C, I, K]) * Rearrange(b, [J, K, C], [C, K, J])
        y0 = Rearrange(prod, [C, I, J], [I, J, C])
    }
    y = Linear(LayerNorm(y0), out=C, use_bias=false) .*
        Sigmoid(Linear(x, out=C, use_bias=false))
}

layer GridAttentionCore(x: [N, N, pair_c], bias_map: [heads, N, N], seq_mask: [N];
                        heads: int = 4, pair_c: int = 128) -> (y: [N, N, pair_c]) {
    """Gated attention over one axis of the pair representation, biased by the other axis."""
    let d = pair_c / heads
    q = Rearrange(Linear(x, out=pair_c, use_bias=false), [I, J, (heads, d)], [heads, I, J, d])
    k = Rearrange(Linear(x, out=pair_c, use_bias=false), [I, J, (heads, d)], [heads, I, J, d])
    v = Rearrange(Linear(x, out=pair_c, use_bias=false), [I, J, (heads, d)], [heads, I, J, d])
    scores = (q * k') * (1 / sqrt(d)) .+ Unsqueeze(bias_map, axis=1)
    key_ok = Unsqueeze(Unsqueeze(seq_mask, axis=0), axis=0) .> 0.5
    attn = Softmax(Where(key_ok, scores, -1e9), axis=-1)
    o = Rearrange(attn * v, [heads, I, J, d], [I, J, (heads, d)])
    gate = Sigmoid(Linear(x, out=pair_c, use_bias=false))
    y = Linear(o .* gate, out=pair_c, use_bias=false)
}

layer GridSelfAttention(pair: [N, N, pair_c], seq_mask: [N];
                        heads: int = 4, pair_c: int = 128, transpose: bool = false)
    -> (y: [N, N, pair_c]) {
    """
    Row-wise (`transpose = false`) or column-wise attention. The bias always comes from the
    untransposed pair representation.
    """
    x = LayerNorm(pair)
    bias_map = Rearrange(Linear(x, out=heads, use_bias=false), [I, J, heads], [heads, I, J])
    if transpose {
        yt = GridAttentionCore(Rearrange(x, [I, J, pair_c], [J, I, pair_c]), bias_map, seq_mask;
                               heads, pair_c)
        y = Rearrange(yt, [J, I, pair_c], [I, J, pair_c])
    } else {
        y = GridAttentionCore(x, bias_map, seq_mask; heads, pair_c)
    }
}

layer SingleAttention(single: [N, seq_c], pair: [N, N, pair_c], seq_mask: [N];
                      seq_c: int = 384, pair_c: int = 128, heads: int = 16)
    -> (y: [N, seq_c]) {
    """Self attention over the tokens, biased by the pair representation."""
    let d = seq_c / heads
    x = LayerNorm(single)
    q = Rearrange(Linear(x, out=seq_c), [N1, (heads, d)], [heads, N1, d])
    k = Rearrange(Linear(x, out=seq_c, use_bias=false), [N1, (heads, d)], [heads, N1, d])
    v = Rearrange(Linear(x, out=seq_c, use_bias=false), [N1, (heads, d)], [heads, N1, d])
    gate = Rearrange(Sigmoid(Linear(x, out=seq_c, use_bias=false)), [N1, (heads, d)],
                     [heads, N1, d])
    pair_logits = Rearrange(Linear(LayerNorm(pair), out=heads, use_bias=false),
                            [I, J, heads], [heads, I, J])
    scores = (q * k') * (1 / sqrt(d)) .+ pair_logits .+
        1e9 * Unsqueeze(Unsqueeze(seq_mask .- 1.0, axis=0), axis=0)
    o = Rearrange((Softmax(scores, axis=-1) * v) .* gate, [heads, N1, d], [N1, (heads, d)])
    y = Linear(o, out=seq_c, use_bias=false)
}

layer MSAAttention(msa: [S, N, msa_c], pair: [N, N, pair_c], msa_mask: [S, N];
                   msa_c: int = 64, pair_c: int = 128, heads: int = 8)
    -> (y: [S, N, msa_c]) {
    """
    MSA attention whose weights come from the pair representation alone and are shared by all
    sequences; only the values and the gate come from the MSA.
    """
    let d = msa_c / heads
    x = LayerNorm(msa)
    logits = Rearrange(Linear(LayerNorm(pair), out=heads, use_bias=false), [I, J, heads],
                       [heads, I, J])
    weights = Softmax(logits .+ 1e9 * (Max(msa_mask, axes=0, keepdims=true) .- 1.0), axis=-1)
    v = Rearrange(Linear(x, out=msa_c, use_bias=false), [S1, N1, (heads, d)],
                  [S1, heads, N1, d])
    v_avg = Rearrange(Unsqueeze(weights, axis=0) * v, [S1, heads, N1, d], [S1, N1, (heads, d)])
    gate = Sigmoid(Linear(x, out=msa_c, use_bias=false))
    y = Linear(v_avg .* gate, out=msa_c, use_bias=false)
}

layer MSABlock(msa: [S, N, msa_c], pair: [N, N, pair_c], msa_mask: [S, N], seq_mask: [N];
               msa_c: int = 64, pair_c: int = 128, msa_heads: int = 8, pair_heads: int = 4,
               outer: int = 32, factor: int = 4)
    -> (msa_out: [S, N, msa_c], pair_out: [N, N, pair_c]) {
    """One block of the MSA module: the MSA updates the pair representation and itself."""
    pair_mask = Unsqueeze(seq_mask, axis=1) .* Unsqueeze(seq_mask, axis=0)
    pair = pair .+ OuterProductMean(msa, msa_mask; msa_c, mid=outer, pair_c)
    msa = msa .+ MSAAttention(msa, pair, msa_mask; msa_c, pair_c, heads=msa_heads)
    msa = msa .+ PlainTransition(msa; dim=msa_c, factor)
    pair = pair .+ TriangleMultiplication(pair, pair_mask; pair_c, incoming=false)
    pair = pair .+ TriangleMultiplication(pair, pair_mask; pair_c, incoming=true)
    pair = pair .+ GridSelfAttention(pair, seq_mask; heads=pair_heads, pair_c, transpose=false)
    pair = pair .+ GridSelfAttention(pair, seq_mask; heads=pair_heads, pair_c, transpose=true)
    pair = pair .+ PlainTransition(pair; dim=pair_c, factor)
    msa_out = msa
    pair_out = pair
}

layer PairformerBlock(pair: [N, N, pair_c], single: [N, seq_c], seq_mask: [N];
                      pair_c: int = 128, seq_c: int = 384, pair_heads: int = 4,
                      single_heads: int = 16, factor: int = 4)
    -> (pair_out: [N, N, pair_c], single_out: [N, seq_c]) {
    """One Pairformer block: triangle updates and grid attention on the pair, then the single."""
    pair_mask = Unsqueeze(seq_mask, axis=1) .* Unsqueeze(seq_mask, axis=0)
    pair = pair .+ TriangleMultiplication(pair, pair_mask; pair_c, incoming=false)
    pair = pair .+ TriangleMultiplication(pair, pair_mask; pair_c, incoming=true)
    pair = pair .+ GridSelfAttention(pair, seq_mask; heads=pair_heads, pair_c, transpose=false)
    pair = pair .+ GridSelfAttention(pair, seq_mask; heads=pair_heads, pair_c, transpose=true)
    pair = pair .+ PlainTransition(pair; dim=pair_c, factor)
    single = single .+ SingleAttention(single, pair, seq_mask; seq_c, pair_c,
                                       heads=single_heads)
    single = single .+ PlainTransition(single; dim=seq_c, factor)
    pair_out = pair
    single_out = single
}

layer Trunk(prev_single: [N, seq_c], prev_pair: [N, N, pair_c], s_inputs: [N, s_c],
            rel: [N, N, 139], token_bonds: [N, N], msa_feat: [S, N, 34], msa_mask: [S, N],
            seq_mask: [N]; s_c: int = 447, pair_c: int = 128, seq_c: int = 384, msa_c: int = 64,
            msa_blocks: int = 4, msa_heads: int = 8, pair_heads: int = 4,
            single_heads: int = 16, outer: int = 32, pairformer_blocks: int = 48)
    -> (single_out: [N, seq_c], pair_out: [N, N, pair_c]) {
    """
    One pass of the trunk: pair and single representation from the input features and the
    previous pass, the MSA module, and the Pairformer stack.
    """
    pair = Unsqueeze(Linear(s_inputs, out=pair_c, use_bias=false), axis=1) .+
        Unsqueeze(Linear(s_inputs, out=pair_c, use_bias=false), axis=0)
    pair = pair .+ Linear(LayerNorm(prev_pair), out=pair_c, use_bias=false)
    pair = pair .+ Linear(rel, out=pair_c, use_bias=false)
    pair = pair .+ Linear(Unsqueeze(token_bonds, axis=-1), out=pair_c, use_bias=false)
    msa = Linear(msa_feat, out=msa_c, use_bias=false) .+
        Unsqueeze(Linear(s_inputs, out=msa_c, use_bias=false), axis=0)
    for b in 0:msa_blocks {
        (msa, pair) = MSABlock(msa, pair, msa_mask, seq_mask; msa_c, pair_c, msa_heads,
                               pair_heads, outer, factor=4)
    }
    single = Linear(s_inputs, out=seq_c, use_bias=false) .+
        Linear(LayerNorm(prev_single), out=seq_c, use_bias=false)
    for b in 0:pairformer_blocks {
        (pair, single) = PairformerBlock(pair, single, seq_mask; pair_c, seq_c, pair_heads,
                                         single_heads, factor=4)
    }
    single_out = single
    pair_out = pair
}

layer NoiseEmbedding(noise_level: [1], weight: [dim], bias: [dim];
                     dim: int = 256, sigma_data: float = 16.0) -> (y: [dim]) {
    """Fourier embedding `cos(2π (t w + b))` of `¼ log(t / σ_data)`."""
    t = 0.25 * log(noise_level ./ sigma_data)
    y = cos(6.283185307179586 * (t .* weight .+ bias))
}

layer DiffusionConditioning(pair: [N, N, pair_c], single: [N, seq_c], s_inputs: [N, s_c],
                            rel: [N, N, 139], noise_level: [1], fourier_weight: [noise_dim],
                            fourier_bias: [noise_dim];
                            s_c: int = 447, pair_c: int = 128, seq_c: int = 384,
                            noise_dim: int = 256,
                            factor: int = 2, sigma_data: float = 16.0)
    -> (pair_out: [N, N, pair_c], single_out: [N, seq_c]) {
    """
    Conditioning of the denoiser: the trunk pair representation with the relative features and
    the trunk single representation with the input features and the noise embedding, each
    projected and refined by two transitions.
    """
    pair_cond = Linear(LayerNormScale(Concat(pair, rel, axis=-1); dim=pair_c + 139),
                       out=pair_c, use_bias=false)
    for i in 0:2 {
        pair_cond = pair_cond .+ PlainTransition(pair_cond; dim=pair_c, factor)
    }
    single_cond = Linear(LayerNormScale(Concat(single, s_inputs, axis=-1); dim=seq_c + s_c),
                         out=seq_c, use_bias=false)
    n = NoiseEmbedding(noise_level, fourier_weight, fourier_bias; dim=noise_dim, sigma_data)
    single_cond = single_cond .+
        Reshape(Linear(LayerNormScale(n; dim=noise_dim), out=seq_c, use_bias=false), [1, seq_c])
    for i in 0:2 {
        single_cond = single_cond .+ PlainTransition(single_cond; dim=seq_c, factor)
    }
    pair_out = pair_cond
    single_out = single_cond
}

layer DiffusionAttention(x: [N, dim], ctx: [N, cond_dim], pair_logits: [heads, N, N],
                         seq_mask: [N]; dim: int = 768, cond_dim: int = 384, heads: int = 16)
    -> (y: [N, dim]) {
    """Token self attention of the denoiser, conditioned through adaptive layer norm."""
    let d = dim / heads
    xn = AdaLayerNorm(x, ctx; dim, cond_dim)
    q = Rearrange(Linear(xn, out=dim), [N1, (heads, d)], [heads, N1, d])
    k = Rearrange(Linear(xn, out=dim, use_bias=false), [N1, (heads, d)], [heads, N1, d])
    v = Rearrange(Linear(xn, out=dim, use_bias=false), [N1, (heads, d)], [heads, N1, d])
    scores = (q * k') * (1 / sqrt(d)) .+ pair_logits .+
        1e9 * Unsqueeze(Unsqueeze(seq_mask .- 1.0, axis=0), axis=0)
    o = Rearrange(Softmax(scores, axis=-1) * v, [heads, N1, d], [N1, (heads, d)])
    gate = Sigmoid(Linear(xn, out=dim, use_bias=false))
    y = Linear(o .* gate, out=dim, use_bias=false) .* Sigmoid(Linear(ctx, out=dim))
}

layer DiffusionTransformer(x: [N, dim], ctx: [N, cond_dim], pair_cond: [N, N, pair_c],
                           seq_mask: [N]; dim: int = 768, cond_dim: int = 384,
                           pair_c: int = 128, blocks: int = 24, super_size: int = 4,
                           heads: int = 16, factor: int = 2) -> (y: [N, dim]) {
    """
    24 token blocks in super blocks of four: the pair logits of the four blocks of a super block
    are projected together.
    """
    assert blocks % super_size == 0, "`super_size` must divide `blocks`"
    let n_super = blocks / super_size
    pn = LayerNormScale(pair_cond; dim=pair_c)
    for sb in 0:n_super {
        pl = Rearrange(Linear(pn, out=super_size * heads, use_bias=false),
                       [I, J, (super_size, heads)], [super_size, heads, I, J])
        for j in 0:super_size {
            x = x .+ DiffusionAttention(x, ctx, pl[j], seq_mask; dim, cond_dim, heads)
            x = x .+ ConditionedTransition(x, ctx; dim, cond_dim, factor)
        }
    }
    y = x
}

layer DiffusionStep(c: [M, atom_c], ref_pos: [M, 3], atom_mask: [M],
                    @dtype(:int64) ref_space_uid: [M], @dtype(:int64) atom_token: [M],
                    @dtype(:int64) key_index: [S, keys],
                    @dtype(:int64) pair_index: [S, queries, keys], seq_mask: [N],
                    rel: [N, N, 139], s_inputs: [N, s_c], pair: [N, N, pair_c],
                    single: [N, seq_c], fourier_weight: [noise_dim],
                    fourier_bias: [noise_dim], positions_noisy: [M, 3], noise_level: [1];
                    s_c: int = 447, queries: int = 32, keys: int = 128, pair_c: int = 128,
                    seq_c: int = 384,
                    atom_c: int = 128, atom_pair_c: int = 16, token_c: int = 768,
                    atom_blocks: int = 3, atom_heads: int = 4, noise_dim: int = 256,
                    blocks: int = 24, super_size: int = 4, token_heads: int = 16,
                    sigma_data: float = 16.0) -> (y: [M, 3]) {
    """
    One denoising step: conditioning, atom encoder, token transformer, atom decoder, and the
    preconditioned combination of the noisy positions with the predicted update.
    """
    (pair_cond, single_cond) = DiffusionConditioning(pair, single, s_inputs, rel, noise_level,
                                                     fourier_weight, fourier_bias;
                                                     s_c, pair_c, seq_c, noise_dim, factor=2,
                                                     sigma_data)
    (token_act, skip, q_cond, k_cond, atom_pair, q_mask) = DiffusionAtomEncoder(
        c, ref_pos, atom_mask, ref_space_uid, atom_token, key_index, pair_index, single,
        pair_cond, positions_noisy, noise_level;
        tokens=size(seq_mask, 0), queries, keys, atom_c, atom_pair_c, token_c, seq_c, pair_c,
        blocks=atom_blocks, heads=atom_heads, sigma_data)
    act = token_act .+ Linear(LayerNormScale(single_cond; dim=seq_c), out=token_c,
                              use_bias=false)
    act = DiffusionTransformer(act, single_cond, pair_cond, seq_mask; dim=token_c,
                               cond_dim=seq_c, pair_c, blocks, super_size, heads=token_heads,
                               factor=2)
    upd = AtomDecoder(LayerNormScale(act; dim=token_c), skip, q_cond, k_cond, atom_pair, q_mask,
                      key_index, atom_token; queries, keys, token_c, atom_c, atom_pair_c,
                      blocks=atom_blocks, heads=atom_heads)
    let s2 = sigma_data * sigma_data
    denom = noise_level .* noise_level .+ s2
    y = ((s2 ./ denom) .* positions_noisy .+
         ((noise_level * sigma_data) ./ sqrt(denom)) .* upd) .* Unsqueeze(atom_mask, axis=-1)
}

layer RandomAugmentation(positions: [M, 3], atom_mask: [M]) -> (y: [M, 3]) {
    """Centers the atoms and applies a random rotation and translation (`random_augmentation`)."""
    let c = 3
    mask = Unsqueeze(atom_mask, axis=-1)
    center = Sum(mask .* positions, axes=0, keepdims=true) ./
        (Sum(mask, axes=0, keepdims=true) .+ 1e-6)
    v = random_normal(shape=[2, c])
    v0 = v[0]
    v1 = v[1]
    e0 = L2Normalize(v0; eps=1e-10)
    r1 = v1 .- e0 .* Sum(v1 .* e0)
    e1 = L2Normalize(r1; eps=1e-10)
    e2 = Stack(e0[1] .* e1[2] .- e0[2] .* e1[1], e0[2] .* e1[0] .- e0[0] .* e1[2],
               e0[0] .* e1[1] .- e0[1] .* e1[0], axis=0)
    rot = Stack(e0, e1, e2, axis=0)
    y = ((positions .- center) * rot .+ random_normal(shape=[c])) .* mask
}

layer DistogramHead(pair: [N, N, pair_c], seq_mask: [N];
                    pair_c: int = 128, bins: int = 64, first_break: float = 2.3125,
                    last_break: float = 21.6875, threshold: float = 8.001)
    -> (distogram: [N, N, bins], contact_probs: [N, N]) {
    """
    Symmetric distance logits over 64 bins and the probability of a contact, the bins whose
    upper edge is at most 8 Å.
    """
    let step = (last_break - first_break) / (bins - 2)
    let contact = for i in 0:bins {
        yield ifelse(first_break + step * i <= threshold, 1.0, 0.0)
    }
    half = Linear(pair, out=bins, use_bias=false)
    distogram = half .+ Rearrange(half, [I, J, bins], [J, I, bins])
    pair_mask = Unsqueeze(seq_mask, axis=1) .* Unsqueeze(seq_mask, axis=0)
    contact_probs = Sum(Softmax(distogram, axis=-1) .* const(contact), axes=-1) .* pair_mask
}

model AlphaFold3(target_feat: [N, 63], msa_feat: [S, N, 34], seq_mask: [N], msa_mask: [S, N],
                 @dtype(:int64) residue_index: [N], @dtype(:int64) token_index: [N],
                 @dtype(:int64) asym_id: [N], @dtype(:int64) entity_id: [N],
                 @dtype(:int64) sym_id: [N], token_bonds: [N, N], ref_pos: [M, 3],
                 ref_mask: [M], ref_element: [M, 128], ref_charge: [M],
                 ref_atom_name_chars: [M, 4, 64], atom_mask: [M],
                 @dtype(:int64) ref_space_uid: [M], @dtype(:int64) atom_token: [M];
                 queries: int = 32, keys: int = 128, msa_c: int = 64, msa_blocks: int = 4,
                 msa_heads: int = 8, outer: int = 32, pair_c: int = 128, seq_c: int = 384,
                 pairformer_blocks: int = 48, pair_heads: int = 4, single_heads: int = 16,
                 recycles: int = 10, atom_c: int = 128, atom_pair_c: int = 16,
                 atom_blocks: int = 3, atom_heads: int = 4, input_token_c: int = 384,
                 token_c: int = 768, token_blocks: int = 24, super_size: int = 4,
                 token_heads: int = 16, noise_dim: int = 256, sigma_data: float = 16.0,
                 steps: int = 200, gamma_0: float = 0.8, gamma_min: float = 1.0,
                 noise_scale: float = 1.003, step_scale: float = 1.5, smin: float = 0.0004,
                 smax: float = 160.0, schedule_power: int = 7, dist_bins: int = 64)
    -> (positions: [M, 3], distogram: [N, N, dist_bins], contact_probs: [N, N]) {
    """
    AlphaFold 3 (simplified): the atoms of all tokens, flat and padded to a multiple of
    `queries`, are encoded in subsets of 32 queries against 128 keys; the trunk runs `recycles`
    times over the MSA module and the 48 Pairformer blocks; the structure comes from 200
    denoising steps of the diffusion module, and the distogram head from the pair
    representation. Templates, the confidence module and the five samples of the official
    pipeline are left out.
    """
    param fourier_weight: [noise_dim]
    param fourier_bias: [noise_dim]
    let tokens = size(seq_mask, 0)

    # atoms in subsets: 32 queries, whose 128 keys are the window around them
    let half = (keys - queries) / 2
    atoms_q = Reshape(atom_mask, [_, queries])
    starts = min(max(arange(stop=size(atoms_q, 0)) * queries - half, 0), size(ref_pos, 0) - keys)
    key_index = Unsqueeze(starts, axis=1) .+ arange(stop=keys)
    token_q = Reshape(atom_token, [_, queries])
    token_k = Gather(atom_token, key_index)
    pair_index = Unsqueeze(token_q, axis=2) * tokens .+ Unsqueeze(token_k, axis=1)

    c = AtomMeta(ref_pos, ref_mask, ref_element, ref_charge, ref_atom_name_chars; atom_c)
    atom_tokens = InputAtomEncoder(c, ref_pos, atom_mask, ref_space_uid, atom_token, key_index;
                                   tokens, queries, keys, atom_c, atom_pair_c,
                                   token_c=input_token_c, blocks=atom_blocks,
                                   heads=atom_heads)
    s_inputs = Concat(target_feat, atom_tokens, axis=-1)
    rel = RelativeFeatures(residue_index, token_index, asym_id, entity_id, sym_id;
                           rmax=32, smax=2)

    # trunk, run once and then once per recycling iteration
    let s_c = 63 + input_token_c
    let trunk = Trunk(; s_c, pair_c, seq_c, msa_c, msa_blocks, msa_heads, pair_heads,
                      single_heads, outer, pairformer_blocks)
    single = zeros(shape=[tokens, seq_c])
    pair = zeros(shape=[tokens, tokens, pair_c])
    scan i in arange(stop=recycles + 1, step=1.0) {
        (single, pair) = trunk(single, pair, s_inputs, rel, token_bonds, msa_feat, msa_mask,
                               seq_mask)
    }

    # sampling: the noise levels of the schedule and the constants of every step
    let levels = for i in 0:steps + 1 {
        yield sigma_data * (smax^(1.0 / schedule_power) + (1.0 * i / steps) *
                            (smin^(1.0 / schedule_power) -
                             smax^(1.0 / schedule_power)))^schedule_power
    }
    let (hats, scales, deltas) = for i in 0:steps {
        let gamma = ifelse(levels[i + 1] > gamma_min, gamma_0, 0.0)
        let t_hat = levels[i] * (1.0 + gamma)
        yield (t_hat, noise_scale * sqrt(t_hat * t_hat - levels[i] * levels[i]),
               levels[i + 1] - t_hat)
    }
    let denoise = DiffusionStep(; s_c, queries, keys, pair_c, seq_c, atom_c, atom_pair_c,
                                token_c,
                                atom_blocks, atom_heads, noise_dim, blocks=token_blocks,
                                super_size, token_heads, sigma_data)
    x = levels[0] * random_normal_like(ref_pos) .* Unsqueeze(atom_mask, axis=-1)
    scan (t_hat, scale, delta) in (const(hats), const(scales), const(deltas)) {
        noisy = RandomAugmentation(x, atom_mask) .+ scale .* random_normal_like(x)
        clean = denoise(c, ref_pos, atom_mask, ref_space_uid, atom_token, key_index, pair_index,
                        seq_mask, rel, s_inputs, pair, single, fourier_weight, fourier_bias,
                        noisy, Reshape(t_hat, [1]))
        x = noisy .+ (step_scale * delta) .* ((noisy .- clean) ./ t_hat)
    }
    positions = x
    (distogram, contact_probs) = DistogramHead(pair, seq_mask; pair_c, bins=dist_bins)
}
```

- **Fidelity:** simplified. The block holds the atom encoder of the input features, the relative
  features, the trunk (4-block MSA module and 48 Pairformer blocks) with its ten recycles, the
  diffusion conditioning, the denoiser (3-block atom encoder, 24-block token transformer in six
  super blocks of four, 3-block atom decoder) inside the 200-step sampling loop with its random
  augmentation and noise, and the distogram head. Atom attention uses the official layout of
  32 query atoms against the 128 atoms of their window. Defaults are the released ones:
  `pair_c=128`, `seq_c=384`, `msa_c=64`, `atom_c=128`, `atom_pair_c=16`, `token_c=768`,
  4 MSA blocks, 48 Pairformer blocks, 3 atom blocks, 24 token blocks in super blocks of 4,
  10 recycles, 200 steps, 16 token heads of 48 channels, 4 atom heads, 4 pair heads, 16 single
  heads, 8 MSA heads, `rmax=32` (139 relative bins), 64 distance bins, `sigma_data=16.0`.
- **Left out:** the template module (2 blocks) and its features, the confidence module (4 blocks)
  with pLDDT, PAE, PDE and the resolved head, the five diffusion samples per seed and the five
  seeds with their ranking, the reshuffling of the MSA rows between recycles, the training
  losses and the genetic and template search. The flat atom list, the token of every atom and
  the reference conformer are inputs: building them from sequences and CCD components is the
  work of the data pipeline, not of the network.
- **Code findings:** the window of a subset is `clip(32 s - 48, 0, M - 128)`, shifted inwards at
  both ends of the atom list, so the first and the last subsets see a window that is not centred
  on them. The attention bias of the atom cross attention is
  `1e9 (mask_q - 1) (mask_k - 1)`: it is zero for every real query, so padded keys are *not*
  masked, and it is `+1e9` where a padded query meets a padded key. The two projections of the
  per-atom pair conditioning in `_per_atom_conditioning` are computed and then dropped, so the
  released weights carry two unused projections. The Fourier weight and bias of the noise
  embedding are drawn once from `jax.random.PRNGKey(42)` and are therefore constants of the
  released model rather than checkpoint entries; the block declares them as parameters (512 of
  them), because SiNND's generator is another one. Triangle multiplication reads the `2 C`
  channels of projection and gate as `(C, 2)`, not as two halves. Grid self attention takes the
  pair bias from the untransposed pair representation in both orientations (Algorithm 15 of the
  supplement writes `b[k, i]` for the ending orientation). The outer product mean adds its output
  bias before dividing by the masked sequence count plus `1e-3`. MSA attention has no query and
  key projections: the pair projection is the logits, masked by `1e9 (max_s mask - 1)`. The
  layer norm of the single pair logits keeps its offset, while the norms of the diffusion module
  and of the trunk conditioning drop it. `mask_mean` uses `1e-10`, the centring of the
  augmentation `1e-6` and every layer norm `eps = 1e-5`. The paper's Algorithm 1 runs 4 recycles
  and the released code 10; the noise schedule has a step of `1/200`, while the mini-rollout of
  the confidence head during training uses 20 steps.
- **Std ops:** `Linear`, `LayerNorm`, `L2Normalize`, `ReLU`, `SiLU`, `Sigmoid`, `Softmax`,
  `Mean`, `Sum`, `Max`, `SegmentReduce`, `Concat`, `Reshape`, `Rearrange`, `Transpose`, `Unsqueeze`, `Stack`, `Where`,
  `Gather`, `arange`, `zeros`, `const`, `min`, `max`, `sqrt`, `log`, `cos`, `random_normal`,
  `random_normal_like`, `size`, broadcasting arithmetic and elementwise comparisons.
- **Local layers:** `Normalize`, `LayerNormScale`, `PlainTransition`, `AdaLayerNorm`,
  `ConditionedTransition`, `AtomMeta`, `AtomPairCond`, `AtomCrossAttention`, `AtomTransformer`,
  `AtomsToTokens`, `InputAtomEncoder`, `DiffusionAtomEncoder`, `AtomDecoder`, `RelativeFeatures`,
  `OuterProductMean`, `TriangleMultiplication`, `GridAttentionCore`, `GridSelfAttention`,
  `SingleAttention`, `MSAAttention`, `MSABlock`, `PairformerBlock`, `Trunk`, `NoiseEmbedding`,
  `DiffusionConditioning`, `DiffusionAttention`, `DiffusionTransformer`, `DiffusionStep`,
  `RandomAugmentation` and `DistogramHead`.
- **ONNX:** exports with `sinnd-onnx` at opset 23 / IR 11: 12,164 nodes in three graphs (the
  recycling and the sampling loop become `Scan`), 3,441 initializers and 355,170,714 parameters;
  inputs `target_feat [N, 63]`, `msa_feat [S, N, 34]`, `seq_mask [N]`, `msa_mask [S, N]`,
  `residue_index`, `token_index`, `asym_id`, `entity_id`, `sym_id` (int64 `[N]`),
  `token_bonds [N, N]`, `ref_pos [M, 3]`, `ref_mask [M]`, `ref_element [M, 128]`,
  `ref_charge [M]`, `ref_atom_name_chars [M, 4, 64]`, `atom_mask [M]`, `ref_space_uid [M]` and
  `atom_token [M]` (int64); outputs `positions [M, 3]`, `distogram [N, N, 64]` and
  `contact_probs [N, N]`; ops `MatMul` 2553, `Transpose` 1579, `Mul` 1548, `Add` 1219,
  `Reshape` 962, `Unsqueeze` 767, `Sigmoid` 679, `Slice` 537, `LayerNormalization` 530,
  `ReduceMean` 324, `Squeeze` 258, `Sub` 256, `Softmax` 190, `Div` 179, `Sqrt` 167, `Where` 113,
  `Greater` 104, `Constant` 75, `Concat` 27, `Gather` 25, `Relu` 12, `Equal` 8, `ReduceSum` 8,
  `ConstantOfShape` 7, `Range` 6, `Max` 6, `Min` 4, `ScatterND` 4, `ReduceMax` 4, `Shape` 3,
  `Log` 2, `Scan` 2, `RandomNormalLike` 2, `RandomNormal` 2, `And` 1, `Cos` 1. `onnx.checker`
  accepts the full export, and an import back of a reduced export passes `sinnd-check`.
  onnxruntime 1.32 has no kernel for `RandomNormalLike` at opset 22 and above, so the model runs
  there only below that opset or with the random nodes replaced.
- **Fidelity check:** a reduced export (4 query and 8 key atoms per subset, pair channel 8,
  single 12, MSA 8, atom 8, atom pair 4, token 10, one MSA and one Pairformer block, one atom
  block, four token blocks in two super blocks, two heads everywhere, one recycle, two denoising
  steps, 6 distance bins) with fan-in-scaled random weights was run in onnxruntime against an own
  NumPy transcription of the official JAX code, with the random nodes of both implementations
  replaced by the same constants. Over two seeds and two shapes, with padded tokens, MSA rows and
  atoms, the positions agree within 6.3e-4 Å of magnitudes up to 2,500 Å (the first noise level of
  the schedule is `160 σ_data`), the distogram within 3.1e-6 and the contact probabilities within
  3.0e-7.

## References

- **Paper:** Josh Abramson, Jonas Adler, Jack Dunger, Richard Evans, Tim Green, et al.,
  "Accurate structure prediction of biomolecular interactions with AlphaFold 3", Nature 630,
  493-500 (2024). <https://doi.org/10.1038/s41586-024-07487-w>
- **Code:** <https://github.com/google-deepmind/alphafold3> (CC BY-NC-SA 4.0; model parameters
  under the AlphaFold 3 Model Parameters Terms of Use, granted on request)
- **Reference implementation:** Boltz, <https://github.com/jwohlwend/boltz>; RoseTTAFold
  All-Atom, <https://github.com/baker-laboratory/RoseTTAFold-All-Atom>
- **Further reading:** Jeremy Wohlwend et al., "Boltz-1: Democratizing Biomolecular Interaction
  Modeling", bioRxiv (2024), <https://doi.org/10.1101/2024.11.19.624167>; Saro Passaro et al.,
  "Boltz-2: Towards Accurate and Efficient Binding Affinity Prediction", bioRxiv (2025),
  <https://doi.org/10.1101/2025.06.14.659707>; Richard Evans et al., "Protein complex prediction
  with AlphaFold-Multimer", bioRxiv (2022), <https://doi.org/10.1101/2021.10.04.463034>
