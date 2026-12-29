---
name: TimeSformer
aliases: [Time-Space Transformer, TimeSformer-HR, TimeSformer-L, ViViT]
authors: [Gedas Bertasius, Heng Wang, Lorenzo Torresani]
organization: [Facebook AI]
published: 2021-02-09
venue: ICML 2021
field: vision/video
fields: [vision/classification]
tags: [transformer, vision-transformer, divided-attention, space-time-attention, action-recognition, kinetics]
parameters:
  TimeSformer (divided space-time): 121.4M
  ViT-B space-only / joint space-time: 85.9M
compute:
  TimeSformer: 0.59 TFLOPs @ 8x224² (3 views)
license: CC BY-NC 4.0 (code and model zoo)
sinnd: faithful
---

# TimeSformer

TimeSformer is a convolution-free video classifier: a ViT applied to the patches of all frames,
with "divided" space-time attention that alternates attention over time (same patch position
across frames) and over space (patches of one frame) inside every block. It matched or beat 3-D
CNNs on Kinetics at a fraction of their training and inference cost and opened the line of video
transformers.

## Purpose and applications

Built to test whether self-attention alone, initialized from an image ViT, can model video. It is
used for action recognition (Kinetics, Something-Something, Diving-48), long-video modeling with
more frames (TimeSformer-L) and video-text tasks (HowTo100M pre-training); its divided attention
became a standard factorization of video transformers.

## Key innovations

- **Divided space-time attention**: each block first applies temporal attention among the `F`
  tokens at one patch position, then spatial attention among the `N` patches of one frame, then
  the MLP. Attention cost drops from `(NF)²` (joint) to `NF (N + F)`, so higher resolution and
  more frames fit in memory; it was the most accurate of the compared schemes.
- **Systematic comparison of attention schemes**: space-only, joint space-time, divided
  space-time, sparse local-global and axial (time, width, height) attention, all from the same
  ViT.
- **Image pre-training for video transformers**: the spatial attention and MLP weights come from
  an ImageNet ViT-Base; the temporal attention, its extra output projection and the time
  embedding are new.

## Architecture

Reference variant: TimeSformer (divided space-time, ViT-Base, 8x224, Kinetics-400; Hugging Face
`facebook/timesformer-base-finetuned-k400`). Every frame is split into 16x16 patches and embedded
by the ViT patch projection; the spatial position embedding (with a class token) is added per
frame, then a learned time embedding per frame. The `196 x 8` patch tokens (position-major,
frame-minor) and one class token enter 12 divided blocks (768 wide, 12 heads, MLP 3072, GELU,
pre-norm LayerNorm with eps `1e-6`).

| Stage | Operation | Output shape |
|---|---|---|
| Input | 8 RGB frames (0..255), normalized with mean 0.45 and std 0.225 | `[1, 8, 3, 224, 224]` |
| Patch embedding | conv 16x16/16 per frame, class token, position embedding | `[8, 197, 768]` |
| Time embedding | patches regrouped per position, time embedding added | `[1, 1569, 768]` |
| Temporal attention | per patch position over 8 frames, linear, residual | `[1, 1569, 768]` |
| Spatial attention | per frame over 196 patches and the class token (class outputs averaged over frames), residual | `[1, 1569, 768]` |
| MLP | 768 to 3072 to 768, residual; x12 blocks | `[1, 1569, 768]` |
| Head | LayerNorm, class token, linear | `[1, 400]` |

## Features

- Input: clips of 8 frames at 224x224 (frames sampled at a rate of 1/32), TimeSformer-HR 16
  frames at 448x448, TimeSformer-L 96 frames at 224x224; testing on one temporal clip from the
  middle of the video with 3 spatial crops.
- Initialized from ViT-Base pre-trained on ImageNet-21K (or ImageNet-1K).
- Released checkpoints (PyTorch) for Kinetics-400/600, Something-Something-V2 and HowTo100M; the
  K400 models are on Hugging Face.

## Compute and data

- **Training data:** Kinetics-400 and -600, Something-Something-V2, Diving-48, HowTo100M; ViT
  initialization from ImageNet-21K.
- **Training cost:** 416 hours of Kinetics-400 training for TimeSformer, against 444 to 3840 for
  the I3D and SlowFast baselines in the same comparison.
- **Results:** Kinetics-400 top-1 (ImageNet-21K initialization, 3 views): TimeSformer 78.0
  (0.59 TFLOPs), TimeSformer-HR 79.7, TimeSformer-L 80.7; Something-Something-V2: 59.5, 62.5,
  62.3. Attention schemes on K400 / SSv2: space-only 76.9 / 36.6, joint 77.4 / 58.5, divided
  78.0 / 59.5, sparse local-global 75.9 / 56.3, axial 73.5 / 56.2.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| TimeSformer-HR | 2021 | 16 frames at 448x448 | — |
| TimeSformer-L | 2021 | 96 frames at 224x224 | — |
| Joint space-time / space-only | 2021 | One attention over all `NF` tokens, or spatial attention only | — |
| ViViT | 2021 | Tubelet (3-D patch) embedding; four variants: joint attention, factorised encoder (spatial then temporal transformer), factorised self-attention (like divided attention), factorised dot-product | — |

## Lineage

- **Predecessors:** [ViT](vision-transformer.md) (architecture and initialization),
  [I3D](i3d.md) and [SlowFast](slowfast.md) (3-D CNN baselines), [Transformer](transformer.md).
- **Successors:** [VideoMAE](videomae.md) (self-supervised pre-training of video ViTs).

## Strengths and weaknesses

### Strengths

- Cheaper to train and test than 3-D CNNs of similar accuracy; scales to long clips and high
  resolution thanks to divided attention.
- Reuses ImageNet ViT weights; one plain transformer for space and time.

### Weaknesses

- Depends on large-scale image pre-training; weaker on motion-centric data (Something-Something)
  than on appearance-centric Kinetics.
- 121M parameters for the base model; temporal attention adds 35M over the image ViT.
- Code and weights are non-commercial (CC BY-NC 4.0).

## SiNND

```sinnd
import std.nn

layer Attention(x: [N, L, D]; heads: int) -> (y: [N, L, D]) {
    """Multi-head self-attention with a fused qkv projection and an output projection."""
    qkv = Linear(x, out=3D)
    a = ScaledDotProductAttention(qkv[:, :, 0:D], qkv[:, :, D:2D], qkv[:, :, 2D:3D]; heads)
    y = Linear(a, out=D)
}

layer DividedBlock(x: [N, L, D]; frames: int, heads: int) -> (y: [N, L, D]) {
    """
    Divided space-time attention: temporal attention among the tokens of one patch position
    across frames (projected by an extra linear layer), then spatial attention among the patches
    of one frame together with the class token (its outputs averaged over the frames), then the
    MLP; all pre-norm with residuals. The patch tokens are ordered position-major, frame-minor.
    """
    let P = (L - 1) / frames
    cls = x[:, 0:1]
    tokens = x[:, 1:end]
    t = Reshape(tokens, [N * P, frames, D])
    t = Attention(LayerNorm(t, eps=1e-6); heads)
    temporal = tokens + Linear(Reshape(t, [N, P * frames, D]), out=D)
    s = Rearrange(temporal, [N, (P, frames), D], [(N, frames), P, D])
    s = Concat(Reshape(Expand(cls, [N, frames, D]), [N * frames, 1, D]), s, axis=1)
    s = Attention(LayerNorm(s, eps=1e-6); heads)
    cls_update = Mean(Reshape(s[:, 0], [N, frames, D]), axes=(1,))
    patches = Rearrange(s[:, 1:end], [(N, frames), P, D], [N, (P, frames), D])
    h = Concat(cls, temporal, axis=1) + Concat(Unsqueeze(cls_update, axis=1), patches, axis=1)
    y = h + MLP(LayerNorm(h, eps=1e-6))
}

model TimeSformer(video: [1, frames, 3, 224, 224]; frames: int = 8, classes: int = 400)
    -> (logits: [1, classes]) {
    """
    TimeSformer-Base, divided space-time attention, Kinetics-400 (8 frames, 224x224): RGB frames
    (0..255, resized and center-cropped) in, class logits out.
    """
    param class_token: [1, 1, 768]
    param position: [1, 197, 768]
    param time: [1, frames, 768]
    x = (Reshape(video, [frames, 3, 224, 224]) / 255.0 - 0.45) / 0.225
    p = Rearrange(Conv(x, out=768, kernel=16, stride=16), [frames, C, H, W], [frames, (H, W), C])
    p = Concat(Expand(class_token, [frames, 1, 768]), p, axis=1) .+ position
    patches = Rearrange(p[:, 1:end], [frames, P, C], [P, frames, C]) .+ time
    z = Concat(p[0:1, 0:1], Reshape(patches, [1, 196 * frames, 768]), axis=1)
    for i in 0:12 {
        z = DividedBlock(z; frames, heads=12)
    }
    logits = Linear(LayerNorm(z, eps=1e-6)[:, 0], out=classes)
}
```

- **Fidelity:** faithful: `facebook/timesformer-base-finetuned-k400` (the official K400 model in
  transformers) on one view: 8 RGB frames (0..255, resized and center-cropped to 224x224) in,
  normalization and network, logits out. The 3-crop averaging is left out; the position and time
  embeddings are used at their trained sizes (no interpolation). 121,566,352 parameters =
  transformers. With the released weights, the export matches `TimesformerForVideoClassification`
  within 1e-5 on the logits (smooth and noise clips).
- **Std ops:** `Conv`, `Linear`, `LayerNorm`, `MLP` (exact `GELU`), `ScaledDotProductAttention`,
  `Concat`, `Expand`, `Reshape`, `Rearrange`, `Unsqueeze`, `Mean`.
- **Local layers:** `Attention` (fused qkv), `DividedBlock`.
- **ONNX:** exports with `sinnd-onnx` (645 nodes, runs in onnxruntime).

## References

- **Paper:** Gedas Bertasius, Heng Wang, Lorenzo Torresani, "Is Space-Time Attention All You Need
  for Video Understanding?", ICML 2021. <https://arxiv.org/abs/2102.05095>
- **Code:** <https://github.com/facebookresearch/TimeSformer>
- **Reference implementation:** transformers `TimesformerForVideoClassification`,
  <https://huggingface.co/facebook/timesformer-base-finetuned-k400>
- **Further reading:** Anurag Arnab, Mostafa Dehghani, Georg Heigold, Chen Sun, Mario Lučić,
  Cordelia Schmid, "ViViT: A Video Vision Transformer", ICCV 2021,
  <https://arxiv.org/abs/2103.15691>
