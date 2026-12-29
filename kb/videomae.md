---
name: VideoMAE
aliases: [Video Masked Autoencoder]
authors: [Zhan Tong, Yibing Song, Jue Wang, Limin Wang]
organization: [Nanjing University, Tencent AI Lab, Shanghai AI Lab]
published: 2022-03-23
venue: NeurIPS 2022
field: vision/video
fields: [vision/self-supervised]
tags: [transformer, vision-transformer, masked-autoencoder, self-supervised, tube-masking, joint-space-time-attention, action-recognition]
parameters:
  VideoMAE ViT-S: 22M
  VideoMAE ViT-B: 87M
  VideoMAE ViT-L: 305M
  VideoMAE ViT-H: 633M
compute:
  VideoMAE ViT-B: 180 GFLOPs per view @ 16x224² (5 x 3 views)
  VideoMAE ViT-L: 597 GFLOPs per view @ 16x224²
license: CC BY-NC 4.0 (code and checkpoints)
sinnd: faithful
---

# VideoMAE

VideoMAE pre-trains a plain video ViT as a masked autoencoder: it hides 90 to 95 % of the
space-time patches with "tube" masks that are the same in every frame and reconstructs the
missing pixels from the rest. The pre-training needs no labels and no image data, works even on
a few thousand videos, and made vanilla ViTs the strongest backbones for action recognition.

## Purpose and applications

Built to pre-train video transformers without the large labeled image or video datasets they
otherwise need. Pre-trained encoders are fine-tuned for action classification (Kinetics,
Something-Something, UCF101, HMDB51) and action detection (AVA), and serve as video feature
extractors.

## Key innovations

- **Tube masking with an extremely high ratio**: one random 2-D mask of the patch grid is
  repeated over all frames (a tube through time), so a masked patch cannot be copied from its
  neighbor in the next frame; 90 % masking works best, 95 % still works (75 % in image MAE).
- **Asymmetric encoder-decoder for video**: the ViT encoder sees only the visible 10 % of the
  cube tokens (joint space-time attention is then affordable); a light decoder (4 blocks, half
  the width) reconstructs the normalized pixels of the masked cubes with an MSE loss.
- **Data efficiency and data quality**: VideoMAE trains from scratch on 3.5K videos (HMDB51), and
  the domain of the pre-training data matters more than its size.

## Architecture

Reference variant: VideoMAE ViT-B/16, pre-trained for 1600 epochs on Kinetics-400 and fine-tuned
on it (Hugging Face `MCG-NJU/videomae-base-finetuned-kinetics`). The clip of 16 frames is cut into
2x16x16 cubes ("tubelets") by a 3-D convolution; fixed sinusoidal position embeddings (one per
cube, not learned) are added; 12 pre-norm blocks with joint space-time attention over all 1568
tokens (768 wide, 12 heads, query and value biases, no key bias, MLP 3072, GELU); the classifier
averages all tokens, normalizes and projects.

| Stage | Operation | Output shape |
|---|---|---|
| Input | 16 RGB frames (0..255), normalized with the ImageNet mean and std | `[1, 16, 3, 224, 224]` |
| Cube embedding | conv `2x16x16` stride `2x16x16` | `[1, 768, 8, 14, 14]` |
| Tokens | flatten, sinusoidal position table | `[1, 1568, 768]` |
| Encoder | 12 blocks of joint space-time attention and MLP | `[1, 1568, 768]` |
| Head | mean over tokens, LayerNorm, linear | `[1, 400]` |

Pre-training (left out of the block): the tube mask keeps 10 % of the 196 grid positions in all
8 time slices (157 tokens); the encoder runs on them only; the decoder (4 blocks, width 384) gets
the encoded tokens plus a shared mask token with position embeddings for the masked cubes and
predicts their 2x16x16x3 pixels, normalized per cube.

## Features

- Input: 16 frames sampled with stride 4 (Kinetics) at 224x224; testing with 5 clips x 3 crops on
  Kinetics, 2 x 3 on Something-Something; 320x320 and 32-frame fine-tuning for the largest models.
- Pre-training data: the target dataset itself (Kinetics-400, Something-Something V2, UCF101,
  HMDB51) or Kinetics-700; no ImageNet or other extra data.
- Released checkpoints (PyTorch) for ViT-S/B/L/H pre-trained and fine-tuned; ViT-B checkpoints in
  transformers (`VideoMAEModel`, `VideoMAEForPreTraining`, `VideoMAEForVideoClassification`).

## Compute and data

- **Training data:** Kinetics-400 (about 240K videos), Something-Something V2 (169K), UCF101
  (9.5K), HMDB51 (3.5K), AVA for detection.
- **Training cost:** 800 or 1600 pre-training epochs with 90 % tube masking; the encoder then
  processes only a tenth of the tokens.
- **Results:** Kinetics-400 top-1 (no extra data, 5x3 views): ViT-S 79.0, ViT-B 81.5, ViT-L
  85.2, ViT-H 86.6, ViT-H at 320 and 32 frames 87.4; Something-Something V2: ViT-B 70.8, ViT-L
  74.3 (16 frames) and 75.4 (32 frames); UCF101 91.3, HMDB51 62.6 without extra data; AVA 39.5
  mAP (ViT-H, Kinetics-400).

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| VideoMAE ViT-S / L / H | 2022 | Encoder sizes 22M, 305M, 633M parameters | — |
| VideoMAE pre-training model | 2022 | Encoder on the visible 10 % of tokens, 4-block decoder of width 384 reconstructing masked cubes | — |
| VideoMAE at 320 / 32 frames | 2022 | Fine-tuned at higher resolution and with more frames | — |

## Lineage

- **Predecessors:** [MAE](mae.md) (masked image autoencoder), [BEiT](beit.md) and masked
  modeling, [ViT](vision-transformer.md), [TimeSformer](timesformer.md) and ViViT (video
  transformers with cube embeddings).

## Strengths and weaknesses

### Strengths

- Self-supervised and data-efficient: strong results without labels or image pre-training, even
  on small datasets.
- Cheap pre-training thanks to the 90 % masking; a plain ViT backbone with standard attention.
- State-of-the-art accuracy among methods without extra data on Kinetics and Something-Something.

### Weaknesses

- Fine-tuned inference uses joint space-time attention over all 1568 tokens: quadratic cost
  (180 GFLOPs per view for ViT-B, 15 views on Kinetics).
- Pre-training is long (800 to 1600 epochs); reconstruction of pixels emphasizes low-level detail.
- Code and checkpoints are non-commercial (CC BY-NC 4.0).

## SiNND

```sinnd
import std.nn

layer Block(x: [N, L, D]; heads: int) -> (y: [N, L, D]) {
    """Pre-norm ViT block; the query and value projections have biases, the key has none."""
    h = LayerNorm(x, eps=1e-6)
    a = ScaledDotProductAttention(Linear(h, out=D), Linear(h, out=D, use_bias=false),
                                  Linear(h, out=D); heads)
    x = x + Linear(a, out=D)
    y = x + MLP(LayerNorm(x, eps=1e-6))
}

model VideoMAE(video: [1, 16, 3, 224, 224]; classes: int = 400) -> (logits: [1, classes]) {
    """
    VideoMAE ViT-B/16 fine-tuned on Kinetics-400 (16 frames, 224x224, tubelets 2x16x16): RGB
    frames (0..255, resized and center-cropped) in, class logits out (mean of all tokens).
    """
    state position: [1, 1568, 768]
    mean = Reshape(const((0.485, 0.456, 0.406)), [1, 3, 1, 1, 1])
    deviation = Reshape(const((0.229, 0.224, 0.225)), [1, 3, 1, 1, 1])
    x = (Rearrange(video, [1, F, C, H, W], [1, C, F, H, W]) / 255.0 .- mean) ./ deviation
    p = Conv(x, out=768, kernel=(2, 16, 16), stride=(2, 16, 16))          # [1, 768, 8, 14, 14]
    z = Rearrange(p, [1, D, T, Hp, Wp], [1, (T, Hp, Wp), D]) .+ position
    for i in 0:12 {
        z = Block(z, heads=12)
    }
    logits = Linear(LayerNorm(Mean(z, axes=(1,)), eps=1e-6), out=classes)
}
```

- **Fidelity:** faithful: the fine-tuned ViT-B (`MCG-NJU/videomae-base-finetuned-kinetics`, 1600
  pre-training epochs) on one view: 16 RGB frames (0..255, resized and center-cropped to 224x224)
  in, ImageNet normalization and network, logits out. The pre-training graph (tube masking,
  decoder, loss) is described above, not in the block. The fixed sinusoidal position table is a
  `state` (spec §6.5) filled with the official table. 86,534,800 parameters = transformers, plus
  the 1,204,224 values of that table. LayerNorm eps is 1e-6 as in the official code (the
  transformers port uses 1e-12 in the blocks and 1e-5 before the classifier). With the released
  weights, the export matches `VideoMAEForVideoClassification` within 2e-6 on the logits.
- **Std ops:** `Conv` (3-D tubelets), `Linear`, `LayerNorm`, `MLP` (exact `GELU`),
  `ScaledDotProductAttention`, `Reshape`, `Rearrange`, `Mean`, `const`.
- **Local layers:** `Block`.
- **ONNX:** exports with `sinnd-onnx` (224 nodes, runs in onnxruntime).

## References

- **Paper:** Zhan Tong, Yibing Song, Jue Wang, Limin Wang, "VideoMAE: Masked Autoencoders are
  Data-Efficient Learners for Self-Supervised Video Pre-Training", NeurIPS 2022.
  <https://arxiv.org/abs/2203.12602>
- **Code:** <https://github.com/MCG-NJU/VideoMAE>
- **Reference implementation:** transformers `VideoMAEForVideoClassification`,
  <https://huggingface.co/MCG-NJU/videomae-base-finetuned-kinetics>
