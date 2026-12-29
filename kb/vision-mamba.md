---
name: Vision Mamba
aliases: [Vim, Vim-Ti, Vim-S, Vim-B]
authors: [Lianghui Zhu, Bencheng Liao, Qian Zhang, Xinlong Wang, Wenyu Liu, et al.]
organization: [Huazhong University of Science and Technology, Horizon Robotics, Beijing Academy of Artificial Intelligence]
published: 2024-01-17
venue: ICML 2024
field: vision/classification
fields: [vision/detection, vision/segmentation]
tags: [ssm, mamba, selective-scan, bidirectional, class-token, backbone]
parameters:
  Vim-Ti: 7M
  Vim-S: 26M
  Vim-B: 98M
license: Apache-2.0 (code)
sinnd: faithful
---

# Vision Mamba

A generic vision backbone that replaces the self-attention of a ViT/DeiT encoder by bidirectional
Mamba blocks: the patch sequence, with position embeddings and a class token in its middle, is
processed by a forward and a backward selective state space scan in every block. Cost and memory
grow linearly with the number of patches, so Vim is 2.8x faster than DeiT and needs 86.8% less
GPU memory when extracting features at 1248x1248, while matching or beating DeiT in accuracy.

## Purpose and applications

Self-attention is quadratic in the number of tokens, which limits transformers on
high-resolution images. Mamba models long sequences in linear time with an input-dependent
(selective) state space model, but it is causal and unaware of 2-D position. Vim adapts it to
images with position embeddings and scans in both directions, as a drop-in replacement for the
DeiT encoder. Uses: ImageNet classification, COCO detection and instance segmentation (Cascade
Mask R-CNN), ADE20K semantic segmentation (UperNet) and high-resolution feature extraction.

## Key innovations

- **Bidirectional Mamba block**: the normalized sequence is projected to `x` and a gate `z`; two
  branches with their own causal convolution, step and B/C projections, `A` and `D` scan `x`
  forward and backward; the outputs are gated by `SiLU(z)`, averaged and projected back
  (Alg. 1, bimamba v2 in the code).
- **Position-aware SSM backbone**: learned absolute position embeddings and a class token make a
  pure SSM encoder work as a plain, non-hierarchical vision backbone without attention.
- **Middle class token**: placing the class token in the middle of the patch sequence lets both
  scan directions reach it equally; 76.1% versus 75.2% with a head class token (Table 5).

## Architecture

Like DeiT: 16x16 patches are projected to `D` channels, a class token is inserted in the middle
of the 196 patch tokens and learned position embeddings are added. A stack of 24 residual Vim
blocks follows (RMSNorm, bidirectional Mamba mixer, residual add; drop path 0.1 in training). The
mixer expands to `E = 2D` channels, uses a depthwise causal convolution of width 4, an SSM state
of `N = 16` per channel and a step rank of `D/16`. A final RMSNorm and a linear classifier on the
class token give the logits. Reference variant: Vim-Ti, `D = 192`, `E = 384`.

| Stage | Operation | Output shape |
|---|---|---|
| Input | RGB image | `[N, 3, 224, 224]` |
| Patch embedding | conv 16x16/16, flatten | `[N, 196, 192]` |
| Tokens | class token at position 98, position embeddings | `[N, 197, 192]` |
| Encoder | 24 Vim blocks (forward and backward scans, state 16) | `[N, 197, 192]` |
| Head | RMSNorm, class token | `[N, 192]` |
| Output | linear | `[N, classes]` |

## Features

- RGB input at 224x224; the sequence length grows with the image, and memory and time are linear
  in it, so high-resolution inputs (up to 1248x1248 in the paper) remain practical.
- Long sequence fine-tuning: patch stride 8 with the same patch size for 30 epochs, a 4x longer
  sequence, adds 1.1 to 2.2 points of top-1.
- Official PyTorch code with CUDA kernels of `mamba_ssm` and `causal_conv1d`; Vim-Ti and Vim-S
  weights (with middle class token) on Hugging Face.

## Compute and data

- **Training data:** ImageNet-1K; COCO and ADE20K for downstream tasks.
- **Training cost:** DeiT recipe: AdamW, batch 1024, weight decay 0.05, 300 epochs, cosine
  schedule, learning rate 1e-3, EMA, on 8 A800 GPUs.
- **Results:** ImageNet-1K top-1 (Table 1): Vim-Ti 76.1% (78.3% after long sequence
  fine-tuning), Vim-S 80.3% (81.4%), Vim-B 81.9% (83.2%); DeiT-Ti has 72.2%. ADE20K with
  UperNet: Vim-Ti 41.0 mIoU, Vim-S 44.9. COCO with Cascade Mask R-CNN: Vim-Ti 45.7 box AP and
  39.2 mask AP.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Vim-S, Vim-B | 2024 | `D = 384` (S) and `D = 768` (B), same depth and state | — |
| Vim with long sequence fine-tuning | 2024 | Patch stride 8 instead of 16 (overlapping patches, 729 tokens at 224) | — |
| VMamba | 2024 | Hierarchical four-stage model with 2-D selective scan (SS2D): four scan routes over the patch grid (cross-scan); VMamba-T 30M, 82.6% | — |
| Hier-Vim | 2024 | Hierarchical Vim with four stages, blocks `(2, 2, 5, 2)`, widths `(96, 192, 384, 768)` (appendix) | — |

## Lineage

- **Predecessors:** [Mamba](mamba.md) (selective state spaces), [S4](s4.md) and S4ND,
  [DeiT](deit.md) and [Vision Transformer](vision-transformer.md) (patch tokens, class token,
  training recipe).
- **Successors:** VMamba and other vision SSMs; see also [Mamba-3](mamba-3.md).

## Strengths and weaknesses

### Strengths

- Linear time and memory in the number of patches; efficient at high resolution where DeiT runs
  out of memory.
- Better accuracy than DeiT at the same size (Vim-Ti +3.9 points over DeiT-Ti).
- Plain, non-hierarchical design that reuses the ViT/DeiT recipe and downstream frameworks.

### Weaknesses

- The sequential scans need custom CUDA kernels (`mamba_ssm`, `causal_conv1d`) to be fast;
  generic runtimes execute them as loops over the sequence.
- The 1-D raster order of the scan breaks 2-D neighborhoods; hierarchical 2-D scans (VMamba)
  reach higher accuracy.
- Deep and narrow: 24 sequential blocks for every size, each with two scans.

## SiNND

```sinnd
import std.nn

layer SSMBranch(x: [N, L, E]; states: int = 16, rank: int) -> (y: [N, L, E]) {
    """
    One scan direction of the Vim block: causal depthwise convolution, SiLU, the input-dependent
    step, B and C from one projection, the selective scan and the skip term `D x`.
    """
    param A_log: [E, states]
    param D: [E]
    h = Conv(x', out=E, kernel=4, pad=3, groups=E)
    h = SiLU(h[:, :, 0:L]')                                            # causal: first L outputs
    p = Linear(h, out=rank + 2states, use_bias=false)
    delta = Softplus(Linear(p[..., 0:rank], out=E))                    # step size per channel
    y = SelectiveScan(h, delta, -exp(A_log), p[..., rank:rank + states], p[..., rank + states:end])
    y = y + D .* h
}

layer VimBlock(x: [N, L, D], reverse: [L]; states: int = 16) -> (y: [N, L, D]) {
    """
    Bidirectional Mamba block (Alg. 1): RMSNorm, in-projection to `x` and gate `z`, a forward and
    a backward SSM branch with own weights, gated by SiLU(z), averaged, out-projection.
    """
    let rank = cdiv(D, 16)
    xz = Linear(RMSNorm(x), out=4D, use_bias=false)
    u = xz[..., 0:2D]
    forward = SSMBranch(u; states, rank)
    backward = Gather(SSMBranch(Gather(u, reverse, axis=1); states, rank), reverse, axis=1)
    y = x + Linear((forward + backward) .* SiLU(xz[..., 2D:4D]) * 0.5, out=D, use_bias=false)
}

model VisionMamba(img: [N, 3, 224, 224]; classes: int = 1000, dim: int = 192, depth: int = 24)
    -> (logits: [N, classes]) {
    """Vim-Ti: patch 16, D = 192, 24 blocks, state 16, class token in the middle of the sequence."""
    let L = 197
    let middle = 98
    param class_token: [1, 1, dim]
    param position: [1, L, dim]
    let backwards = for i in 0:L {
        yield L - 1 - i
    }
    reverse = const(backwards)                                         # [197]
    patches = PatchEmbed(img; dim, patch=16)                       # [N, 196, 192]
    x = Concat(patches[:, 0:middle], Expand(class_token, [N, 1, dim]), patches[:, middle:end],
               axis=1) .+ position
    for i in 0:depth {
        x = VimBlock(x, reverse)
    }
    logits = Linear(RMSNorm(x)[:, middle], out=classes)
}
```

- **Fidelity:** faithful: Vim-Ti with middle class token as the official code
  (`vim_tiny_patch16_224_bimambav2_final_pool_mean_abs_pos_embed_with_midclstok_div2`,
  7,148,008 parameters). With the same weights the ONNX export matches a PyTorch transcription of
  the official forward pass with the reference selective scan of `mamba_ssm` (max difference
  1e-8). The backward branch reverses the sequence with `Gather`, as the code flips it. Drop path
  is left out; the fused add-and-norm of the code is the plain pre-norm residual written here.
- **Std ops:** `PatchEmbed`, `RMSNorm`, `Linear`, `Conv` (depthwise), `SiLU`, `Softplus`,
  `SelectiveScan`, `Gather`, `Concat`, `Expand`, `exp`, `const`.
- **Local layers:** `SSMBranch`, `VimBlock`.
- **ONNX:** exports with `sinnd-onnx`; the scans become ONNX `Scan` loops (`--weights random`
  runs in onnxruntime).

## References

- **Paper:** Lianghui Zhu, Bencheng Liao, Qian Zhang, Xinlong Wang, Wenyu Liu, Xinggang Wang,
  "Vision Mamba: efficient visual representation learning with bidirectional state space model",
  ICML 2024. <https://arxiv.org/abs/2401.09417>
- **Code:** <https://github.com/hustvl/Vim>
- **Reference implementation:** Hugging Face model card `hustvl/Vim-tiny-midclstok`
  <https://huggingface.co/hustvl/Vim-tiny-midclstok>
- **Further reading:** Yue Liu, Yunjie Tian, Yuzhong Zhao, Hongtian Yu, Lingxi Xie, Yaowei Wang,
  Qixiang Ye, Jianbin Jiao, Yunfan Liu, "VMamba: visual state space model",
  <https://arxiv.org/abs/2401.10166>; Albert Gu, Tri Dao, "Mamba: linear-time sequence modeling
  with selective state spaces", <https://arxiv.org/abs/2312.00752>
