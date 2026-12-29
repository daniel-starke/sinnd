---
name: DALL·E
aliases: [DALL-E]
authors: [Aditya Ramesh, Mikhail Pavlov, Gabriel Goh, Scott Gray, Chelsea Voss, et al.]
organization: [OpenAI]
published: 2021-02-24
venue: ICML 2021
field: generative/image
fields: [multimodal]
tags: [text-to-image, autoregressive, transformer, discrete-vae, gumbel-softmax, sparse-attention, zero-shot]
parameters:
  DALL-E transformer: 12B
  DALL-E dVAE: 97.6M
compute:
  dVAE encode + decode: 290 GMACs @ 256²
license: Modified MIT (openai/DALL-E)
sinnd: faithful
---

# DALL·E

Text-to-image generation as plain autoregressive language modeling: a discrete VAE compresses a
256x256 image to a 32x32 grid of 8192-way tokens, and a 12-billion-parameter decoder-only
transformer models the caption tokens and the image tokens as one stream. Trained on 250 million
image-text pairs, it generates images from captions without fine-tuning on a captioned benchmark and
showed that scale can carry text-to-image synthesis.

## Purpose and applications

Built to test whether a single autoregressive transformer over text and image tokens, trained on
enough pairs, can generate images from natural language without any text-to-image assumptions (no
multi-scale generators, auxiliary losses or part labels). Used for caption-driven image synthesis
and, as a capability nobody trained for, rudimentary image-to-image translation: with the photo of a
cat as the top half of the token grid and a matching caption, it draws a sketch of the cat below.
Its discrete VAE is the image tokenizer of BEiT; DALL·E 2 and Stable Diffusion replaced the
autoregressive transformer by diffusion.

## Key innovations

- **Two-stage generation with a Gumbel-softmax dVAE**: stage one learns a categorical posterior over
  8192 codebook vectors relaxed with Gumbel-softmax, stage two models the codes with a transformer.
  The relaxation replaces the nearest-neighbor assignment and the straight-through estimator of
  VQ-VAE; the encoder downsamples by 8, so the transformer's context is 192 times smaller than with
  color values as tokens.
- **One stream for text and image**: up to 256 BPE tokens and the 1024 image tokens are concatenated
  and modelled by a single decoder-only transformer, so there is no cross-attention and no separate
  conditioning path.
- **Three sparse attention masks**: text-to-text is causal, every image token sees all text tokens,
  and image-to-image attention is a row, column or convolutional pattern, chosen per layer (a column
  mask in every fourth layer from the second, the convolutional mask in the last layer, else the row
  mask). All three interactions share one attention operation, which the authors found trains better
  than separately normalized text-to-text, image-to-text and image-to-image attentions.
- **Learned padding tokens per text position**: instead of masking padding positions with `-∞`, each
  of the 256 text positions owns a padding token, which is used only when no caption token is
  available; this gave better results on out-of-distribution captions.
- **Per-resblock gradient scaling**: every resblock has its own loss scale, which avoids the
  underflow of 16-bit gradients in deep models and made mixed-precision training stable beyond a
  billion parameters.
- **Reranking**: 512 samples per caption are ranked by a contrastive image-text model
  ([CLIP](clip.md)), which improves FID and Inception Score.

## Architecture

Reference variant: the 12-billion-parameter model of the paper at 256x256. Stage one is a
convolutional dVAE with bottleneck resblocks: the encoder starts with a 7x7 convolution, runs four
groups of two resblocks (widths 256, 512, 1024, 2048; each resblock has three 3x3 convolutions of a
quarter of its width and a 1x1 convolution, and its output is scaled by 1/64), max-pools by 2
between the groups and ends with a 1x1 convolution to 8192 logits per position. The decoder mirrors
it: 1x1 convolution to 128 channels, four groups of two resblocks (widths 2048, 1024, 512, 256) with
nearest-neighbor 2x upsampling between them, then a 1x1 convolution to six channels, the `mu` and
`log b` of a logit-Laplace distribution over RGB.

Stage two is a sequence of 256 text states and 1024 image states of width 3968. The text states are
a start token and the caption (vocabulary 16,384) with position embeddings, then padding vectors;
the image states are a start token and the codes (vocabulary 8192) without the last one, each summed
with the row and column embedding of the code that the state predicts. 64 pre-norm transformer
layers with 62 heads of 64 dims follow. Row attention sees the last 33 image states in raster order,
down to the one in the same column of the previous row, column attention the states of the same
column, and convolutional attention an 11x11 neighborhood with wraparound. Layer 1 uses the row
mask, layer 2 the column mask, layers 3 to 62 repeat row, row, row, column, layer 63 is row
attention and layer 64 convolutional attention. A final LayerNorm and an unembedding give the logits
of the next code.

| Stage | Operation | Output shape |
|---|---|---|
| Input | Caption (at most 256 BPE tokens) and a 256x256 image | `[N, 256]`, `[N, 3, 256, 256]` |
| dVAE encoder | 7x7 conv, 4x2 resblocks, 3 max pools, ReLU, 1x1 conv | `[N, 8192, 32, 32]` |
| Image tokens | Argmax over the 8192 logits | `[N, 32, 32]` |
| Embeddings | Text + position or padding vector, image + row + column embedding | `[N, 1280, 3968]` |
| Transformer | 64 layers: sparse attention (row/column/conv), MLP of 15,872 | `[N, 1280, 3968]` |
| Logits | LayerNorm and unembedding of the 1024 image states | `[N, 1024, 8192]` |
| dVAE decoder | 1x1 conv, 4x2 resblocks, 3 nearest 2x upsamplings, ReLU, 1x1 conv | `[N, 6, 256, 256]` |

## Features

- 256x256 RGB images as 1024 tokens of vocabulary 8192; lowercased captions of up to 256 BPE tokens
  of vocabulary 16,384.
- Zero-shot text-to-image and prompt-driven image-to-image generation.
- The dVAE is released (`encoder.pkl`, `decoder.pkl`) for training own generative models; the
  transformer weights and the training data are not released.
- Generation is sequential over 1024 image tokens, followed by reranking with a contrastive model.

## Compute and data

- **Training data:** 250 million text-image pairs collected from the internet, including Conceptual
  Captions, text-image pairs from Wikipedia and a filtered subset of YFCC100M; the dVAE is trained
  on the same data.
- **Training cost:** dVAE: 3,000,000 updates on 64 16 GB V100 with batch 512; transformer: 430,000
  updates on 1024 16 GB V100 with batch 1024, 24 GB of weights in 16-bit precision.
- **Results:** zero-shot on MS-COCO, human evaluators find its samples more realistic than those of
  DF-GAN 90% of the time and closer to the caption 93% of the time; its FID is within 2 points of
  the best prior model, and about 6 points better than all when images are blurred with radius 1. On
  CUB it is nearly 40 FID points behind the best prior model. The gains from reranking diminish
  beyond 32 samples per caption.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| DALL·E mini (Craiyon) | 2021 | Open model with a VQGAN tokenizer and a BART encoder-decoder | — |
| VQGAN | 2020 | Discrete autoencoder with perceptual and adversarial losses instead of the dVAE | [VQGAN](vqgan.md) |
| Parti | 2022 | Encoder-decoder transformer (up to 20B parameters) over ViT-VQGAN tokens | — |
| MaskGIT / Muse | 2022 | Parallel iterative decoding of masked tokens instead of raster autoregression | [MaskGIT](maskgit.md) |
| DALL·E 2 | 2022 | CLIP image latents with a diffusion prior and decoder | — |
| Latent diffusion / Stable Diffusion | 2021 | Continuous VAE latents and a U-Net denoiser instead of discrete tokens | [Latent diffusion](latent-diffusion.md) |

## Lineage

- **Predecessors:** [VQ-VAE](vq-vae.md) (discrete codes and the two-stage recipe),
  [Sparse Transformer](sparse-transformer.md) (the transformer and its row and column attention),
  Image Transformer.
- **Successors:** [BEiT](beit.md) (the dVAE as a tokenizer for masked image modeling), Parti,
  [MaskGIT](maskgit.md) (parallel decoding of image tokens), DALL·E 2 and
  [latent diffusion](latent-diffusion.md), which replaced token autoregression.

## Strengths and weaknesses

### Strengths

- One model, one objective and one sequence: text conditioning needs no extra module, and the same
  recipe covers image-to-image prompts.
- The dVAE is trained without EMA updates, restarts or a commitment loss; a large KL weight (6.6)
  keeps the use of the 8192 codes high.
- Strong zero-shot results from data and scale alone, and an image tokenizer that is reusable on its
  own.

### Weaknesses

- 1024 sequential forward passes per image, and many samples per caption for reranking.
- Heavy training (12B parameters, 1024 V100s) and no released transformer weights or data.
- The 32x32 code grid loses high-frequency detail; text is rendered with varying reliability.
- Specialized distributions such as the birds of CUB are modeled much worse than by models trained
  on them.

## SiNND

```sinnd
import std.nn

# --- stage 1: the discrete VAE that turns 256x256 images into 32x32 codes ---

layer DVAEBlock(x: [N, C, H, W]; out: int, first: int, last: int, blocks: int = 8)
    -> (y: [N, out, H, W]) {
    """
    Bottleneck resblock of the dVAE: four convolutions with a ReLU before each, all but the last
    with `out / 4` channels; `first` and `last` are the outer kernel sizes, the inner ones are
    3x3. The branch is scaled by `1 / blocks²`, a 1x1 convolution adapts the width of the skip.
    """
    let hidden = out / 4
    h = Conv(ReLU(x), out=hidden, kernel=first, pad=:same)
    h = Conv(ReLU(h), out=hidden, kernel=3, pad=:same)
    h = Conv(ReLU(h), out=hidden, kernel=3, pad=:same)
    h = Conv(ReLU(h); out, kernel=last, pad=:same) / (1.0 * blocks^2)
    if C == out {
        y = x + h
    } else {
        y = Conv(x; out, kernel=1) + h
    }
}

layer DVAEEncoder(x: [N, 3, H, W]; hidden: int, vocab: int)
    -> (logits: [N, vocab, H / 8, W / 8]) {
    """
    A 7x7 convolution, four groups of two resblocks (widths `hidden`, 2`hidden`, 4`hidden` and
    8`hidden`) with 2x2 max pooling between the groups, ReLU and a 1x1 convolution to the logits
    of the `vocab` codes.
    """
    h = Conv(x, out=hidden, kernel=7, pad=:same)
    for level in 0:4 {
        if level > 0 {
            h = MaxPool(h, kernel=2)
        }
        for i in 0:2 {
            h = DVAEBlock(h, out=hidden * 2^level, first=3, last=1)
        }
    }
    logits = Conv(ReLU(h), out=vocab, kernel=1)
}

layer DVAEDecoder(z: [N, vocab, H, W]; hidden: int, init: int = 128)
    -> (mu: [N, 3, 8H, 8W], log_b: [N, 3, 8H, 8W]) {
    """
    A 1x1 convolution to `init` channels, four groups of two resblocks (widths 8`hidden` down to
    `hidden`) with nearest-neighbor 2x upsampling between the groups, ReLU and a 1x1 convolution
    to the parameters of a logit-Laplace distribution of every color value.
    """
    h = Conv(z, out=init, kernel=1)
    for level in 0:4 {
        if level > 0 {
            h = Resize(h, scale=(2, 2))
        }
        for i in 0:2 {
            h = DVAEBlock(h, out=hidden * 2^(3 - level), first=1, last=3)
        }
    }
    (mu, log_b) = Split(Conv(ReLU(h), out=6, kernel=1), (3, 3), axis=1)
}

model DalleDVAE(x: [N, 3, H, W]; hidden: int = 256, vocab: int = 8192, eps: float = 0.1)
    -> (reconstruction: [N, 3, H, W], codes: [N, H / 8, W / 8]) {
    """
    Stage one: compresses an image with values in [0, 1] to codes (32x32 for 256x256 pixels) and
    reconstructs it. The codes are the argmax of the encoder logits; the Gumbel-softmax relaxation
    is training only. Colors are mapped to `[eps, 1 - eps]` before the encoder and back after it.
    """
    codes = ArgMax(DVAEEncoder((1.0 - 2.0 * eps) * x + eps; hidden, vocab), axis=1)
    one_hot = Equal(Unsqueeze(codes, axis=1), Reshape(arange(vocab), [vocab, 1, 1]))
    (mu, log_b) = DVAEDecoder(Where(one_hot, 1.0, 0.0); hidden)
    reconstruction = min(max((sigmoid(mu) - eps) / (1.0 - 2.0 * eps), 0.0), 1.0)
}

# --- stage 2: the sparse autoregressive transformer over text and image tokens ---

layer DalleMask(x: [N, L, D]; text: int, side: int, kernel: int,
                pattern: enum(:row, :column, :conv)) -> (mask: [L, L]) {
    """
    Additive attention mask (paper Figure 11). Every state sees the text states up to itself; an
    image state sees the image states at the distances `d >= 0` in raster order with `d <= side`
    (`:row`), those of its column (`:column`), or those at most `kernel ÷ 2` columns away, with
    wraparound, among the last `kernel ÷ 2 + 1` rows of states (`:conv`).
    """
    let half = kernel ÷ 2
    key = Unsqueeze(arange(L), axis=0)
    d = Unsqueeze(arange(L), axis=1) - key
    if pattern == :row {
        visible = LessEqual(d, side)
    } else if pattern == :column {
        visible = Equal(Mod(d, side), 0)
    } else {
        visible = And(Less(d, (half + 1) * side), LessEqual(Mod(d + half, side), 2 * half))
    }
    visible = And(GreaterEqual(d, 0), Or(Less(key, text), visible))
    mask = Where(visible, 0.0, -1.0e9)
}

layer DalleBlock(x: [N, L, D], mask: [L, L]; heads: int) -> (y: [N, L, D]) {
    """Self-attention with the sparse mask of the layer and an MLP of width `4D`, both pre-norm."""
    h = x + MultiHeadAttention(LayerNorm(x), mask=mask; heads)
    y = h + MLP(LayerNorm(h), act=QuickGELU)
}

model Dalle(@dtype(:int64) text: [N, T], @dtype(:bool) padding: [N, T],
            @dtype(:int64) image: [N, I];
            dim: int = 3968, heads: int = 62, layers: int = 64, text_length: int = 256,
            side: int = 32, kernel: int = 11, text_vocab: int = 16384, image_vocab: int = 8192)
    -> (logits: [N, I + 1, image_vocab]) {
    """
    Stage two: a decoder-only sparse transformer over the caption (at most 255 BPE tokens after
    the start of text, `padding` marks the unused ones) and the codes of the image known so far in
    raster order. The embeddings follow Figure 10: text tokens have position embeddings, unused
    text positions a learned padding vector each, image states the row and column embedding of the
    code they predict. Returns the logits of the next image code at every image state; sampling
    draws from the last one and repeats until all `side²` codes are known.
    """
    let Lt = T + 1
    let Li = I + 1
    param start_of_text: [dim]
    param start_of_image: [dim]
    param text_positions: [text_length, dim]
    param paddings: [text_length, dim]
    param rows: [side, dim]
    param columns: [side, dim]
    words = Embedding(text, num=text_vocab; dim) .+ text_positions[1:Lt]
    words = Where(Unsqueeze(padding, axis=-1), paddings[1:Lt], words)
    codes = Concat(Expand(start_of_image, [N, 1, dim]), Embedding(image, num=image_vocab; dim),
                   axis=1)
    raster = arange(Li)
    codes = codes .+ Gather(rows, FloorDiv(raster, side)) .+ Gather(columns, Mod(raster, side))
    h = Concat(Expand(start_of_text + text_positions[0], [N, 1, dim]), words, codes, axis=1)
    row = DalleMask(h, text=Lt, pattern=:row; side, kernel)
    column = DalleMask(h, text=Lt, pattern=:column; side, kernel)
    conv = DalleMask(h, text=Lt, pattern=:conv; side, kernel)
    for i in 0:layers {
        if i == layers - 1 {
            h = DalleBlock(h, conv; heads)
        } else if i % 4 == 1 {
            h = DalleBlock(h, column; heads)
        } else {
            h = DalleBlock(h, row; heads)
        }
    }
    logits = Linear(LayerNorm(h[:, Lt:end]), out=image_vocab)
}
```

- **Fidelity:** faithful. `DalleDVAE` is the released dVAE, 97,616,006 parameters (53,786,240 in the
  encoder, 43,829,766 in the decoder), with the color mapping of the official notebook. With the
  released weights the export gives the same codes as an own torch transcription of the official
  modules for a 256x256 pattern and 64x96 noise, and the same reconstructions within 2.2e-6. `Dalle`
  is the 12B transformer, 12,227,812,864 parameters. It was never released and follows the paper:
  the embeddings of Figure 10, the masks of Figure 11, the layer schedule of Appendix B.1 and, for
  what the paper leaves open, the Sparse Transformer it builds on (pre-norm, an MLP of four times
  the width with `x * sigmoid(1.702 x)` as GELU). With random weights at the size of Figure 11 (6
  text and 16 image states, 3x3 kernel) it matches an own transcription of the paper, which takes
  its masks from the pixels of that figure, within 4.8e-7. The paper shows the convolutional mask
  only for a 3x3 kernel; the rule of the block for larger kernels is derived from it.
- **Left out:** the BPE tokenizer (token ids and the padding mask are inputs), the unembedding of
  the text tokens (training only), the sampling loop and the contrastive reranking.
- **Std ops:** `Conv`, `ReLU`, `MaxPool`, `Resize`, `Split`, `ArgMax`, `Equal`, `Unsqueeze`,
  `Reshape`, `arange`, `Where`, `min`, `max`, `sigmoid`, `LessEqual`, `Mod`, `And`, `Less`,
  `GreaterEqual`, `Or`, `MultiHeadAttention`, `LayerNorm`, `MLP`, `QuickGELU`, `Embedding`,
  `Concat`, `Expand`, `Gather`, `FloorDiv`, `Linear`.
- **Local layers:** `DVAEBlock`, `DVAEEncoder`, `DVAEDecoder`, `DalleMask`, `DalleBlock`.
- **ONNX:** both models export with `sinnd-onnx` (206 and 1380 nodes); `Dalle` is larger than 2 GiB
  and needs `--external-data` or `--weights inputs`.

## References

- **Paper:** Aditya Ramesh, Mikhail Pavlov, Gabriel Goh, Scott Gray, Chelsea Voss, Alec Radford,
  Mark Chen, Ilya Sutskever, "Zero-Shot Text-to-Image Generation", ICML 2021,
  <https://arxiv.org/abs/2102.12092>
- **Code:** <https://github.com/openai/DALL-E> (the released dVAE; the transformer was not released)
- **Reference implementation:** `OpenAIDiscreteVAE` and the sparse attention layers of
  <https://github.com/lucidrains/DALLE-pytorch>
- **Further reading:** Rewon Child, Scott Gray, Alec Radford, Ilya Sutskever, "Generating Long
  Sequences with Sparse Transformers", 2019, <https://arxiv.org/abs/1904.10509>; Niki Parmar et al.,
  "Image Transformer", 2018, <https://arxiv.org/abs/1802.05751>; Aditya Ramesh et al., "Hierarchical
  Text-Conditional Image Generation with CLIP Latents", 2022, <https://arxiv.org/abs/2204.06125>
