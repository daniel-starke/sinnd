---
name: BEiT
aliases: [BERT Pre-Training of Image Transformers, BEiT-B, BEiT-L]
authors: [Hangbo Bao, Li Dong, Songhao Piao, Furu Wei]
organization: [Harbin Institute of Technology, Microsoft Research]
published: 2021-06-15
venue: ICLR 2022
field: vision/self-supervised
fields: [vision/classification, vision/segmentation]
tags: [transformer, vit, self-supervised, masked-image-modeling, visual-tokens, dvae, relative-position-bias, layer-scale, pre-training]
parameters:
  BEiT-B: 86M
  BEiT-L: 307M
license: MIT (code)
sinnd: faithful
---

# BEiT

BERT-style pre-training for vision transformers: an image is seen both as 16x16 patches and as a
14x14 grid of discrete visual tokens from a pre-trained dVAE tokenizer. About 40% of the patches
are masked blockwise and replaced by a learned mask embedding, and the transformer predicts the
visual tokens of the masked positions. BEiT made masked image modeling competitive with
contrastive pre-training (BEiT-L 86.3% ImageNet-1K top-1 from ImageNet-1K alone)
and started the line of BEiT v2, BEiT-3 and MAE.

## Purpose and applications

Vision transformers need much more data than convnets, and in 2021 self-supervised ViT
pre-training relied on contrastive or self-distillation methods. BEiT transfers masked language
modeling to images: since pixels are too low-level to predict well, it predicts discrete visual
tokens instead. It is used to pre-train ViT backbones for image classification and semantic
segmentation, and its recipe (mask token, relative position bias, LayerScale) carried over to
BEiT v2 and the multimodal BEiT-3.

## Key innovations

- **Masked image modeling with visual tokens**: the targets are the indices (vocabulary 8192) of
  the DALL-E dVAE tokenizer for each patch; the model predicts them at masked positions with a
  softmax classifier, so the task is classification instead of pixel regression.
- **Two views of an image**: patches are the input, visual tokens the targets; both form a 14x14
  grid at 224x224, so every patch has one target token.
- **Blockwise masking**: random rectangular blocks (at least 16 patches, aspect ratio 0.3 to 1/0.3,
  Alg. 1) are masked until about 40% of the patches (at most 75) are covered; this helps over
  random patch masking, especially for pixel targets (Table 4).

## Architecture

The backbone is a ViT-B/16 encoder with the improvements of the paper: a relative position bias
shared by all layers during pre-training instead of absolute position embeddings, LayerScale with
initial value 0.1 on both residual branches, LayerNorm epsilon 1e-6, and biases only for the
query and value projections. Masked patches have their embedding replaced by a learned `[M]`
vector before a class token is prepended. After the final LayerNorm, a linear masked image
modeling head over the 8192 visual tokens is applied to the patch positions; the loss is the
cross-entropy at the masked ones. For fine-tuning, the head is replaced by average pooling and a
classifier (or a segmentation decoder), and the relative bias is copied to every layer.
Reference variant: BEiT-B in pre-training form.

| Stage | Operation | Output shape |
|---|---|---|
| Input | RGB image, mask of 196 patches | `[N, 3, 224, 224]`, `[N, 196]` |
| Patch embedding | conv 16x16/16 | `[N, 196, 768]` |
| Masking | masked patches replaced by `[M]`, class token prepended | `[N, 197, 768]` |
| Encoder | 12 blocks, 12 heads, shared relative position bias, LayerScale | `[N, 197, 768]` |
| Head | LayerNorm, patch positions | `[N, 196, 768]` |
| Output | linear over the visual token vocabulary | `[N, 196, 8192]` |

## Features

- Pre-training on unlabeled images at 224x224; the off-the-shelf DALL-E tokenizer provides the
  targets and is not trained further.
- Fine-tuning at 224 or 384 with ImageNet labels, optionally with intermediate fine-tuning on
  ImageNet-22k; segmentation with UperNet on ADE20K.
- Code and checkpoints (ImageNet-1K and ImageNet-22k pre-trained, fine-tuned) in the official
  `unilm` repository; timm and Hugging Face Transformers implement the model.

## Compute and data

- **Training data:** ImageNet-1K training set (about 1.2M images, labels not used); ImageNet-22k
  for the larger runs; the tokenizer was trained on 250M images by DALL-E.
- **Training cost:** about 500k steps (800 epochs) at batch 2048, Adam, learning rate 1.5e-3 with
  10 warm-up epochs and cosine decay, weight decay 0.05, stochastic depth 0.1; about five days on
  16 V100 32GB GPUs.
- **Results:** ImageNet-1K fine-tuning top-1 after ImageNet-1K pre-training (Table 1): BEiT-B
  83.2%, BEiT-L 85.2%, BEiT-L at 384 86.3%. With intermediate fine-tuning on ImageNet-22k
  (Table 6): BEiT-B 86.8% and BEiT-L 88.4% at 384, BEiT-L 88.6% at 512; with an in-house set of
  70M labeled images BEiT-L 89.5% at 512. ADE20K with UperNet: BEiT-B 45.6 mIoU, 47.7 with
  intermediate fine-tuning (Table 3). Linear probing (Table 9): BEiT-B 56.7%, BEiT-L 73.5%.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| BEiT-L | 2021 | 24 blocks, width 1024, 16 heads; LayerScale initial value 1e-5 | — |
| BEiT v2 | 2022 | Semantic visual tokenizer trained by vector-quantized knowledge distillation (VQ-KD) | — |
| BEiT-3 | 2022 | Multiway transformer pre-trained by masked modeling on images, text and image-text pairs | — |
| MAE | 2021 | Pixel targets, no mask tokens in the encoder, 75% random masking, light decoder | [MAE](mae.md) |

## Lineage

- **Predecessors:** [BERT](bert.md) (masked language modeling),
  [Vision Transformer](vision-transformer.md) and [DeiT](deit.md), the DALL-E dVAE tokenizer
  ([DALL-E](dall-e.md)), CaiT (LayerScale).
- **Successors:** [MAE](mae.md), BEiT v2, BEiT-3, and masked image modeling in general.

## Strengths and weaknesses

### Strengths

- Masked image modeling on par with or better than contrastive pre-training (MoCo v3, DINO) on
  ImageNet-1K fine-tuning and better on ADE20K (Table 1, 3).
- Simple transfer of the BERT recipe; the same encoder is fine-tuned for classification and
  dense prediction.
- Needs no negative pairs or large batches for the self-supervised task.

### Weaknesses

- Depends on an external tokenizer trained on 250M images, an extra model and data source.
- Mask tokens go through the whole encoder, so pre-training is slower than MAE's sparse encoder.
- Representations need fine-tuning: linear probing of BEiT-B reaches 56.7% versus 78.2% for
  DINO-B (Table 9).

## SiNND

```sinnd
import std.nn

layer BEiTBlock(x: [N, T, D], bias: [H, T, T]; heads: int) -> (y: [N, T, D]) {
    """
    Pre-norm ViT block with LayerScale (`gamma`, initialized to 0.1) and the shared relative
    position bias added to the attention logits; the qkv projection has q and v biases only.
    """
    let size = D / heads
    param q_bias: [D]
    param v_bias: [D]
    param gamma_1: [D]
    param gamma_2: [D]
    h = LayerNorm(x, eps=1e-6)
    qkv = Linear(h, out=3D, use_bias=false) .+ Concat(q_bias, zeros([D]), v_bias, axis=0)
    qkv = Rearrange(qkv, [N, T, (S, heads, size)], [S, N, heads, T, size])  # S: q, k, v
    a = Softmax(qkv[0] * (1 / sqrt(size)) * qkv[1]' .+ bias) * qkv[2]
    x = x + gamma_1 .* Linear(Rearrange(a, [N, heads, T, size], [N, T, (heads, size)]), out=D)
    y = x + gamma_2 .* MLP(LayerNorm(x, eps=1e-6), hidden=4D)
}

model BEiT(img: [N, 3, 224, 224], @dtype(:bool) masked: [N, 196];
           vocab: int = 8192, heads: int = 12)
    -> (logits: [N, 196, vocab]) {
    """
    BEiT-B masked image modeling: masked patches are replaced by a learned [M] embedding, a ViT-B
    encoder with shared relative position bias predicts the visual token of every patch.
    """
    let side = 14
    let distances = (2side - 1)^2 + 3                                  # 729 offsets + 3 for [CLS]
    let index = for i in 0:side^2 + 1 {
        let row = for j in 0:side^2 + 1 {
            let (a, b) = (i - 1, j - 1)
            let dy = a ÷ side - b ÷ side + side - 1
            let dx = a % side - b % side + side - 1
            yield ifelse(i == 0, ifelse(j == 0, distances - 1, distances - 3),
                         ifelse(j == 0, distances - 2, dy * (2side - 1) + dx))
        }
        yield row
    }
    param class_token: [1, 1, 768]
    param mask_token: [1, 1, 768]
    param table: [distances, heads]
    "Relative position bias table shared by all layers."
    bias = Rearrange(Gather(table, const(index)), [T, Tk, heads], [heads, T, Tk])
    x = PatchEmbed(img, dim=768, patch=16)                             # [N, 196, 768]
    w = Where(Unsqueeze(masked, axis=-1), 1.0, 0.0)
    x = x .* (1 - w) + mask_token .* w                                 # blockwise masking
    x = Concat(Expand(class_token, [N, 1, 768]), x, axis=1)
    for i in 0:12 {
        x = BEiTBlock(x, bias; heads)
    }
    logits = Linear(LayerNorm(x, eps=1e-6)[:, 1:end], out=vocab)       # MIM head
}
```

- **Fidelity:** faithful: the pre-training forward pass of `beit_base_patch16_224_8k_vocab` with
  the defaults of `run_beit_pretraining.py` (shared relative position bias, no absolute position
  embedding, LayerScale) as the official code: 91,965,776 parameters including the MIM head. With
  the same weights and mask, the ONNX export matches a transcription of the official forward pass
  (max difference 6e-8). The head is applied to all 196 patch positions, as with
  `return_all_tokens`; the code selects the masked ones (a data-dependent count), which the
  cross-entropy loss then uses. The mask is an input, since blockwise masking is a sampling loop
  outside the network; the dVAE tokenizer, the loss and stochastic depth are left out.
- **Std ops:** `PatchEmbed`, `Where`, `Unsqueeze`, `Concat`, `Expand`, `Gather`, `const`,
  `LayerNorm`, `Linear`, `MLP`, `Softmax`, `zeros`, `Rearrange`.
- **Local layers:** `BEiTBlock` (attention with q/v biases, relative position bias and
  LayerScale).
- **ONNX:** exports with `sinnd-onnx` (`--weights random` runs in onnxruntime).

## References

- **Paper:** Hangbo Bao, Li Dong, Songhao Piao, Furu Wei, "BEiT: BERT pre-training of image
  transformers", ICLR 2022. <https://arxiv.org/abs/2106.08254>
- **Code:** <https://github.com/microsoft/unilm/tree/master/beit>
- **Reference implementation:** timm `beit_base_patch16_224`
  <https://github.com/huggingface/pytorch-image-models/blob/main/timm/models/beit.py>
- **Further reading:** Zhiliang Peng, Li Dong, Hangbo Bao, Qixiang Ye, Furu Wei, "BEiT v2: masked
  image modeling with vector-quantized visual tokenizers", <https://arxiv.org/abs/2208.06366>;
  Wenhui Wang et al., "Image as a foreign language: BEiT pretraining for all vision and
  vision-language tasks", <https://arxiv.org/abs/2208.10442>
