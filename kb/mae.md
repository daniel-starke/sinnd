---
name: Masked Autoencoder
aliases: [MAE, Masked Autoencoders Are Scalable Vision Learners]
authors: [Kaiming He, Xinlei Chen, Saining Xie, Yanghao Li, Piotr Dollár, et al.]
organization: [Facebook AI Research (FAIR)]
published: 2021-11-11
venue: CVPR 2022
field: vision/self-supervised
fields: [vision/classification, vision/detection, vision/segmentation, vision/video]
tags: [transformer, vit, self-supervised, masked-image-modeling, autoencoder, pre-training]
parameters:
  MAE ViT-B/16 (encoder and decoder): 112M
  ViT-B/16 encoder: 86M
  ViT-L/16 encoder: 303M
  ViT-H/14 encoder: 629M
license: CC BY-NC 4.0 (code and weights)
sinnd: faithful
---

# Masked Autoencoder

A self-supervised pre-training method for vision transformers: mask a large random subset of
image patches (75%), encode only the visible ones with a ViT, and let a small decoder reconstruct
the pixels of the masked patches. The asymmetric design makes pre-training 3x faster or more, and
fine-tuned MAE models set the ImageNet-1K-only record of the time (ViT-H 87.8%) and transfer well
to detection and segmentation.

## Purpose and applications

Masked language modeling made pre-training on unlabeled text the default in NLP, but masked
prediction lagged behind contrastive methods in vision: images are spatially redundant, so
missing patches are easy to fill in from neighbors. MAE makes the task hard with a very high
masking ratio and makes it cheap by not running the encoder on masked patches. It is the
pre-training of many ViT backbones (the image encoders of SAM and SAM 2, Hiera, VideoMAE) and a baseline
for masked image modeling.

## Key innovations

- **Asymmetric encoder-decoder**: the encoder sees only the visible patches, without mask
  tokens; a lightweight decoder (8 blocks of width 512 for every encoder) takes the encoded
  patches plus shared mask tokens at their positions and predicts the pixels. The encoder
  processes a quarter of the tokens, which cuts pre-training time and memory.
- **High masking ratio**: masking 75% of the patches uniformly at random gives a non-trivial
  self-supervisory task and the best fine-tuning and linear-probing accuracy (Fig. 5).
- **Pixel targets**: the loss is the mean squared error on the masked patches, on per-patch
  normalized pixels; no tokenizer (unlike BEiT) and no data augmentation beyond random resized
  crops are needed.

## Architecture

Pre-training: 16x16 patches are embedded and get fixed 2-D sin-cos position embeddings. Per
sample, the patches are shuffled by the argsort of uniform noise and the first 25% are kept.
A class token is prepended and the standard ViT encoder (pre-norm blocks, LayerNorm epsilon 1e-6)
processes the 50 tokens. A linear layer maps them to the decoder width; mask tokens fill the
removed positions, the sequence is unshuffled to the original order and decoder position
embeddings are added. Eight transformer blocks and a linear layer predict the 768 pixel values of
every patch; the loss uses only the masked ones. Fine-tuning drops the decoder and uses the
encoder on all patches. Reference variant: ViT-B/16 with the default decoder.

| Stage | Operation | Output shape |
|---|---|---|
| Input | RGB image | `[N, 3, 224, 224]` |
| Patch embedding | conv 16x16/16, sin-cos position embedding | `[N, 196, 768]` |
| Masking | keep 49 random patches, prepend class token | `[N, 50, 768]` |
| Encoder | 12 ViT-B blocks, 12 heads, LayerNorm | `[N, 50, 768]` |
| Decoder input | linear to 512, mask tokens, unshuffle, position embedding | `[N, 197, 512]` |
| Decoder | 8 blocks, 16 heads, LayerNorm | `[N, 197, 512]` |
| Output | linear to 16·16·3 pixels per patch, mask | `[N, 196, 768]`, `[N, 196]` |

## Features

- Pre-training on ImageNet-1K alone, without labels; no augmentation besides random resized
  cropping and flipping.
- Encoder cost proportional to the visible fraction: with 75% masking and the light decoder,
  pre-training runs 2.8 to 4.1x faster than with mask tokens in the encoder (Table 2).
- Pre-trained and fine-tuned ViT-B, ViT-L and ViT-H checkpoints, PyTorch code (the original
  TensorFlow/TPU implementation was re-implemented); timm loads the encoders.

## Compute and data

- **Training data:** ImageNet-1K training set (1.28M images, no labels); COCO, ADE20K,
  iNaturalist and Places for transfer.
- **Training cost:** 800 or 1600 epochs, AdamW, base learning rate 1.5e-4 scaled by batch/256,
  batch 4096, 40 warm-up epochs, cosine decay; ViT-L for 1600 epochs takes 31 hours on 128
  TPU-v3 cores.
- **Results:** ImageNet-1K fine-tuning top-1 (Table 3): ViT-B 83.6%, ViT-L 85.9%, ViT-H 86.9%,
  ViT-H at 448 87.8%. COCO with Mask R-CNN (Table 4): ViT-B 50.3 box AP and 44.9 mask AP, ViT-L
  53.3 and 47.2. ADE20K with UperNet (Table 5): ViT-B 48.1 mIoU, ViT-L 53.6.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| MAE ViT-L/16, ViT-H/14 | 2021 | Larger encoders, same decoder (512 wide, 8 blocks) | — |
| MAE spatiotemporal | 2022 | Video MAE with random space-time masking, optimal ratio 90% | — |
| VideoMAE | 2022 | Video MAE with tube masking at 90% to 95% | [VideoMAE](videomae.md) |
| Hiera | 2023 | MAE on a simplified hierarchical ViT, masking whole mask units | [Hiera](hiera.md) |
| BEiT | 2021 | Earlier masked image modeling: predicts discrete visual tokens, mask tokens in the encoder | [BEiT](beit.md) |

## Lineage

- **Predecessors:** [Autoencoder](autoencoder.md) (denoising autoencoders),
  [BERT](bert.md) (masked language modeling), [BEiT](beit.md),
  [Vision Transformer](vision-transformer.md).
- **Successors:** [VideoMAE](videomae.md), [Hiera](hiera.md),
  [Segment Anything](segment-anything.md) (MAE pre-trained image encoder), [ConvNeXt](convnext.md)
  V2 (FCMAE).

## Strengths and weaknesses

### Strengths

- Simple: pixels as targets, random masking, no tokenizer, no negative pairs, little
  augmentation.
- Fast and memory-efficient pre-training because the encoder skips 75% of the patches.
- Scales to huge ViTs on ImageNet-1K alone and transfers well to detection and segmentation.

### Weaknesses

- Representations are less linearly separable than contrastive ones (lower linear-probing
  accuracy); fine-tuning, even of a few blocks, is needed (Fig. 9).
- The sparse encoder input suits plain ViTs; hierarchical and convolutional backbones need
  special handling (mask units in Hiera, sparse convolution in ConvNeXt V2).
- Code and weights are licensed for non-commercial use only.

## SiNND

```sinnd
import std.nn

layer EncoderBlock(x: [N, T, D]; heads: int) -> (y: [N, T, D]) {
    """Pre-norm ViT block with LayerNorm epsilon 1e-6 and MLP ratio 4."""
    x = x + MultiHeadAttention(LayerNorm(x, eps=1e-6); heads)
    y = x + MLP(LayerNorm(x, eps=1e-6), hidden=4D)
}

layer SelectTokens(x: [N, L, D], indices: [N, K]) -> (y: [N, K, D]) {
    """Per-sample gather of the tokens at `indices` along the sequence, as a one-hot product."""
    picks = Where(Unsqueeze(indices, axis=-1) .== arange(L), 1.0, 0.0)    # [N, K, L]
    y = picks * x
}

model MaskedAutoencoder(img: [N, 3, 224, 224]; keep: int = 49)
    -> (pred: [N, 196, 768], mask: [N, 196]) {
    """
    MAE ViT-B/16 pre-training: random masking of 75% of the patches (`keep` of 196 visible), ViT-B
    encoder on the visible patches only, light decoder (512 wide, 8 blocks) predicting pixels.
    """
    let L = 196
    param class_token: [1, 1, 768]
    param mask_token: [1, 1, 512]
    state position: [1, L + 1, 768]
    "Fixed 2-D sin-cos position embedding of the encoder, class token first."
    state decoder_position: [1, L + 1, 512]
    "Fixed 2-D sin-cos position embedding of the decoder."
    x = PatchEmbed(img, dim=768, patch=16) .+ position[:, 1:end]       # [N, 196, 768]
    # random masking: argsort of uniform noise; the first `keep` patches stay visible
    (_, shuffle) = TopK(random_uniform_like(x[..., 0]), k=L, largest=false)
    (_, restore) = TopK(shuffle, k=L, largest=false)                   # inverse permutation
    mask = Where(restore .>= keep, 1.0, 0.0)                           # 1 = removed
    x = SelectTokens(x, shuffle[:, 0:keep])                            # [N, 49, 768]
    x = Concat(Expand(class_token .+ position[:, 0:1], [N, 1, 768]), x, axis=1)
    for i in 0:12 {
        x = EncoderBlock(x, heads=12)
    }
    x = Linear(LayerNorm(x, eps=1e-6), out=512)                        # decoder embedding
    tokens = Concat(x[:, 1:end], Expand(mask_token, [N, L - keep, 512]), axis=1)
    x = Concat(x[:, 0:1], SelectTokens(tokens, restore), axis=1) .+ decoder_position
    for i in 0:8 {
        x = EncoderBlock(x, heads=16)
    }
    pred = Linear(LayerNorm(x, eps=1e-6), out=768)[:, 1:end]           # 16 x 16 x 3 pixels
}
```

- **Fidelity:** faithful: the pre-training forward pass of `mae_vit_base_patch16` (ViT-B/16 encoder,
  decoder 512 wide with 8 blocks and 16 heads) as the official code: 111,655,680 parameters, and the
  two sin-cos position embeddings (252,160 values) as `state`. With the noise as input, the ONNX
  export matches a transcription of the official forward pass (max difference 4e-8, same mask). The
  argsorts are `TopK` over all positions, the per-sample `torch.gather` is a one-hot product
  (`SelectTokens`). The sin-cos tables, the loss (MSE on normalized pixels of the masked patches)
  and `patchify` are left out.
- **Std ops:** `PatchEmbed`, `random_uniform_like`, `TopK`, `Where`, `arange`, `Unsqueeze`,
  `Concat`, `Expand`, `MultiHeadAttention`, `MLP`, `LayerNorm`, `Linear`.
- **Local layers:** `EncoderBlock`, `SelectTokens`.
- **ONNX:** exports with `sinnd-onnx`; onnxruntime runs it only with `--opset 21` or lower, since
  it lacks the opset 22 kernel of `RandomUniformLike` (interop §4.3).

## References

- **Paper:** Kaiming He, Xinlei Chen, Saining Xie, Yanghao Li, Piotr Dollár, Ross Girshick,
  "Masked autoencoders are scalable vision learners", CVPR 2022.
  <https://arxiv.org/abs/2111.06377>
- **Code:** <https://github.com/facebookresearch/mae>
- **Reference implementation:** timm `vit_base_patch16_224.mae` (encoder)
  <https://github.com/huggingface/pytorch-image-models/blob/main/timm/models/vision_transformer.py>
- **Further reading:** Christoph Feichtenhofer, Haoqi Fan, Yanghao Li, Kaiming He, "Masked
  autoencoders as spatiotemporal learners", <https://arxiv.org/abs/2205.09113>
