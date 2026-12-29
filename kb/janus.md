---
name: Janus
aliases: [Janus-Pro]
authors: [Chengyue Wu, Xiaokang Chen, Zhiyu Wu, Yiyang Ma, Xingchao Liu, et al.]
organization: [DeepSeek-AI, The University of Hong Kong, Peking University]
published: 2024-10-17
venue: CVPR 2025
field: multimodal
fields: [language, generative/image]
tags: [transformer, decoder-only, llama, siglip, vq-gan, image-tokens, vision-language, text-to-image, autoregressive, classifier-free-guidance]
parameters:
  Janus-1.3B: 2.09B
  Janus-Pro-1B: 2.09B
  Janus-Pro-7B: 7.42B
license: MIT (code), DeepSeek Model License (weights)
sinnd: faithful
---

# Janus

Janus reads and draws images with one language model, but with two different image encoders. A
SigLIP encoder supplies the meaning of an image for questions, a codebook its details for drawing.
Janus-Pro is the same model with more and better data and up to 7 billion parameters for the
language model.

## Purpose and applications

To answer questions, a model needs to know what an image shows. To draw one, it needs the fine
structure. Models such as [Chameleon](chameleon.md) use the same image tokens for both and are weak
at understanding. Janus keeps one Transformer and separates only the encoders.

It answers questions about images, describes them and reads text in them, and it draws images for
descriptions. The weights may be used commercially under the rules of their license.

## Key innovations

- **Separate encoders** (Janus, §3.1): one path for understanding and one for drawing meet in the
  same Transformer. In the ablation, a single tokenizer for both is clearly worse at understanding.
- **Better recipe** (Janus-Pro, §2): longer training of the connecting layers, no ImageNet in the
  main stage, 90 million more examples for understanding, and as many synthetic images as real ones,
  72 million.

## Architecture

Reference variant: Janus-Pro-7B. `T` is the length of the text including the image.

| Path | Operation | Output shape |
|---|---|---|
| Reading: image | long side scaled to 384, filled up with gray | `[N, 3, 384, 384]` |
| Reading: encoder | SigLIP ViT-L/16 with 24 blocks | `[N, 576, 1024]` |
| Reading: connection | linear, GELU, linear; replaces 576 marks in the text | `[N, T, 4096]` |
| Drawing: codes | 576 numbers up to 16,384, each a vector of 8 numbers | `[N, 576, 8]` |
| Drawing: connection | linear, GELU, linear | `[N, 576, 4096]` |
| Language model | DeepSeek LLM 7B: 30 blocks of LLaMA with 32 heads | `[N, T, 4096]` |
| Text scores | linear | `[N, T, 102400]` |
| Code scores | linear, GELU, linear | `[N, 576, 16384]` |
| Drawn image | decoder of the [VQGAN](vqgan.md) of LlamaGen | `[N, 3, 384, 384]` |

**Reading** works as in [LLaVA](llava.md), but with all blocks of the image encoder and its last
normalization.

**Drawing** begins after the mark `<begin_of_image>`. The model draws the code for the next patch of
16 x 16 pixels, row by row. Every step also runs without the text, whose tokens are replaced by
padding, and the scores are moved away from that result by a factor of 5.

## Features

- **Input:** text and images of 384 x 384 pixels; 576 tokens per image.
- **Output:** text, or one image of 384 x 384 pixels.
- **Context:** 4,096 tokens.
- **Checkpoints:** Janus-1.3B, Janus-Pro-1B and Janus-Pro-7B, with both image encoders and the image
  decoder.

## Compute and data

- **Training:** three stages: the connecting layers and the code scores alone; the language model
  with text, understanding and drawing; fine-tuning with instructions, in which the SigLIP encoder
  is trained too.
- **Training data, Janus-Pro:** in the last stage 5 parts understanding, 1 part text and 4 parts
  drawing.
- **Training cost:** Janus 7 days on 128 A100 GPUs; Janus-Pro about 9 days on 128 (1B) and 14 days
  on 256 (7B).
- **Results, understanding (Janus / Pro-1B / Pro-7B):** MMBench 69.4 / 75.5 / 79.2, GQA 59.1 / 59.3
  / 62.0, MMMU 30.5 / 36.3 / 41.0, MM-Vet 34.3 / 39.8 / 50.0.
- **Results, drawing (Janus / Pro-1B / Pro-7B):** GenEval 0.61 / 0.73 / 0.80, DPG-Bench 79.68 /
  82.63 / 84.19. Stable Diffusion 3 Medium has 0.74 and 84.08.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Janus-1.3B | 2024 | first version: language model with 24 blocks of width 2,048 and 16 heads | — |
| Janus-Pro-1B | 2025 | the same network with the training of Janus-Pro | — |
| JanusFlow-1.3B | 2024 | draws in the space of the SDXL autoencoder by rectified flow, not by codes; GenEval 0.63 | — |
| Chameleon | 2024 | one tokenizer for reading and drawing | [Chameleon](chameleon.md) |
| Transfusion | 2024 | continuous patches and diffusion in the same Transformer | [Transfusion](transfusion.md) |

## Lineage

- **Predecessors:** [LLaVA](llava.md) (image patches for a language model), SigLIP (image encoder, a
  relative of [CLIP](clip.md)), LlamaGen and [VQGAN](vqgan.md) (codes and image decoder),
  [LLaMA](llama.md) and DeepSeek LLM (language model), [Chameleon](chameleon.md) (reading and
  drawing in one model).
- **Successors:** JanusFlow and Janus-Pro.

## Strengths and weaknesses

### Strengths

- Good at both tasks at a small size: Janus-Pro-7B follows descriptions better than Stable Diffusion
  3 Medium on GenEval.
- Simple: known encoders, one Transformer, one loss.
- Each encoder can be replaced without the other.

### Weaknesses

- 384 x 384 pixels are too few for small print and for fine details such as small faces.
- Drawing takes 576 steps, each with two passes.
- Images it draws cannot be read by it directly, since both paths use different features.
- The codebook loses detail compared with continuous latents.

## SiNND

```sinnd
import std.nn

# --- understanding images ---

layer VisionEncoder(img: [N, 3, H, W]; patch: int, width: int, layers: int, heads: int)
    -> (y: [N, (H / patch) * (W / patch), width]) {
    """The vision transformer of SigLIP, without class token and without its pooling."""
    param positions: [(H / patch) * (W / patch), width]
    x = PatchEmbed(img; dim=width, patch) .+ positions
    for i in 0:layers {
        x = x + MultiHeadAttention(LayerNorm(x, eps=1e-6); heads)
        x = x + MLP(LayerNorm(x, eps=1e-6))
    }
    y = LayerNorm(x, eps=1e-6)
}

layer TwoLinear(x: [B..., C]; hidden: int, out: int) -> (y: [B..., out]) {
    """Connects the parts: features of patches or vectors of image codes to words, words to image codes."""
    y = Linear(GELU(Linear(x, out=hidden)); out)
}

layer Insert(@dtype(:int64) ids: [N, T], words: [V, D], visual: [N, S, D]; image: int) -> (y: [N, T, D]) {
    """Word vectors, in which the `S` tokens <image> of every text are replaced by the patches in order."""
    here = ids .== image
    number = max(CumSum(Where(here, 1, 0), axis=1) - 1, 0)
    # a text without an image must not read beyond the patches
    row = min(number, S - 1) .+ Unsqueeze(arange(N) * S, axis=1)
    y = Where(Unsqueeze(here, axis=2), Gather(Rearrange(visual, [N, S, D], [(N, S), D]), row), Gather(words, ids))
}

# --- the language model ---

layer Attention(x: [N, T, D], c: [N, T, R], s: [N, T, R]; heads: int) -> (y: [N, T, D]) {
    """Causal self-attention of LLaMA with rotary positions."""
    q = RotaryEmbedding(Linear(x, out=D, use_bias=false), c, s; heads)
    k = RotaryEmbedding(Linear(x, out=D, use_bias=false), c, s; heads)
    v = Linear(x, out=D, use_bias=false)
    y = Linear(ScaledDotProductAttention(q, k, v; heads, causal=true), out=D, use_bias=false)
}

layer Decoder(x: [N, T, D]; layers: int, heads: int, hidden: int) -> (y: [N, T, D]) {
    """The language model DeepSeek LLM: the blocks of LLaMA and the final normalization."""
    (c, s) = RotaryCache(Expand(arange(T, step=1.0), [N, T]); dim=D / heads)
    for i in 0:layers {
        x = x + Attention(RMSNorm(x, eps=1e-6), c, s; heads)
        x = x + GatedMLP(RMSNorm(x, eps=1e-6); hidden)
    }
    y = RMSNorm(x, eps=1e-6)
}

# --- drawing images ---

layer ResidualBlock(x: [N, C, H, W]; out: int = C) -> (y: [N, out, H, W]) {
    """Group normalization, Swish and convolution, twice, around a skip connection."""
    h = Conv(SiLU(GroupNorm(x, groups=32, eps=1e-6)); out, kernel=3, pad=:same)
    h = Conv(SiLU(GroupNorm(h, groups=32, eps=1e-6)); out, kernel=3, pad=:same)
    if C == out {
        y = x + h
    } else {
        y = Conv(x; out, kernel=1) + h
    }
}

layer AttentionBlock(x: [N, C, H, W]) -> (y: [N, C, H, W]) {
    """Attention with one head between all places of the map."""
    h = Rearrange(GroupNorm(x, groups=32, eps=1e-6), [N, C, H, W], [N, (H, W), C])
    y = x + Rearrange(MultiHeadAttention(h, heads=1), [N, (H, W), C], [N, C, H, W])
}

layer ImageDecoder(@dtype(:int64) code: [N, h, w]; width: int, multipliers: (int...), channels: int,
                   codes: int, code_dim: int)
    -> (img: [N, 3, h * 2^(len(multipliers) - 1), w * 2^(len(multipliers) - 1)]) {
    """Decoder of the VQGAN of LlamaGen: codebook vectors of length 1 to pixels between -1 and 1."""
    let last = len(multipliers) - 1
    z = Rearrange(L2Normalize(Embedding(code; num=codes, dim=code_dim)), [N, h, w, C], [N, C, h, w])
    x = Conv(Conv(z, out=channels, kernel=1), out=multipliers[last] * width, kernel=3, pad=:same)
    x = ResidualBlock(AttentionBlock(ResidualBlock(x)))
    for i in 0:last + 1 {
        for j in 0:3 {
            x = ResidualBlock(x, out=multipliers[last - i] * width)
            if i == 0 {
                x = AttentionBlock(x)
            }
        }
        if i < last {
            x = Conv(Resize(x, scale=(2, 2)), out=multipliers[last - i] * width, kernel=3, pad=:same)
        }
    }
    img = Conv(SiLU(GroupNorm(x, groups=32, eps=1e-6)), out=3, kernel=3, pad=:same)
}

# --- models ---

model JanusPro(img: [N, 3, resolution, resolution], @dtype(:int64) ids: [N, T]; resolution: int = 384,
               patch: int = 16, width: int = 1024, vision_layers: int = 24, vision_heads: int = 16,
               vocab: int = 102400, dim: int = 4096, layers: int = 30, heads: int = 32,
               hidden: int = 11008, image: int = 100594) -> (logits: [N, T, vocab]) {
    """
    Janus-Pro-7B reads an image. `ids` holds 576 tokens <image_placeholder> at the place of the
    image; `logits[:, t]` scores the token after `ids[:, t]`.
    """
    param words: [vocab, dim]
    features = VisionEncoder(img; patch, width, layers=vision_layers, heads=vision_heads)
    visual = TwoLinear(features; hidden=dim, out=dim)
    y = Decoder(Insert(ids, words, visual; image); layers, heads, hidden)
    logits = Linear(y, out=vocab, use_bias=false)
}

model JanusProAnswer(img: [N, 3, resolution, resolution], @dtype(:int64) prompt: [N, P]; resolution: int = 384,
                     patch: int = 16, width: int = 1024, vision_layers: int = 24, vision_heads: int = 16,
                     vocab: int = 102400, dim: int = 4096, layers: int = 30, heads: int = 32,
                     hidden: int = 11008, image: int = 100594, eos: int = 100001, max_new: int = 512)
    -> (output: [N, P + max_new]) {
    """
    Answers a question about an image with the most probable tokens, up to the end of the sentence
    or `max_new` tokens.
    """
    param words: [vocab, dim]
    let decoder = Decoder(; layers, heads, hidden)
    let head = Linear(; out=vocab, use_bias=false)
    features = VisionEncoder(img; patch, width, layers=vision_layers, heads=vision_heads)
    visual = TwoLinear(features; hidden=dim, out=dim)
    tokens = Concat(prompt, Expand(arange(eos + 1, start=eos), [N, max_new]), axis=1)
    ended = full([N], false)
    step = arange(P + 1, start=P)
    while !All(ended), max=max_new {
        # the causal decoder reads everything again instead of keeping its keys and values
        y = Gather(decoder(Insert(tokens, words, visual; image)), step[0] - 1, axis=1)
        token = Where(ended, eos, ArgMax(head(y), axis=-1))
        tokens = Where(arange(P + max_new) .== step, Unsqueeze(token, axis=1), tokens)
        ended = ended .| (token .== eos)
        step = step + 1
    }
    output = tokens
}

model JanusProPaint(@dtype(:int64) prompt: [N, P]; vocab: int = 102400, dim: int = 4096, layers: int = 30,
                    heads: int = 32, hidden: int = 11008, codes: int = 16384, code_dim: int = 8,
                    rows: int = 24, columns: int = 24, width: int = 128,
                    multipliers: (int...) = (1, 1, 2, 2, 4), channels: int = 256, pad: int = 100015,
                    guidance: float = 5.0, temperature: float = 1.0)
    -> (img: [N, 3, rows * 2^(len(multipliers) - 1), columns * 2^(len(multipliers) - 1)], code: [N, rows, columns]) {
    """
    Draws an image of 384x384 pixels for a text, code by code. `prompt` ends with <begin_of_image>.
    A second pass reads `pad` instead of the text, and `guidance` moves the scores away from it.
    With a `temperature` of 0 the most probable code is taken.
    """
    let S = rows * columns
    let decoder = Decoder(; layers, heads, hidden)
    let connect = TwoLinear(; hidden=dim, out=dim)
    let head = TwoLinear(; hidden=dim, out=codes)
    param words: [vocab, dim]
    param code_vectors: [codes, code_dim]
    inside = (arange(P) .> 0) .& (arange(P) .< P - 1)
    text = Gather(words, Concat(prompt, Where(inside, pad, prompt), axis=0))
    drawn = Expand(arange(1), [N, S])
    step = arange(1)
    while All(step .< S), max=S {
        # the causal decoder reads everything again instead of keeping its keys and values
        x = connect(Gather(code_vectors, Concat(drawn, drawn, axis=0)))
        y = head(Gather(decoder(Concat(text, x, axis=1)), step[0] + P - 1, axis=1))
        scores = guidance * y[0:N] + (1.0 - guidance) * y[N:2N]
        noise = -log(-log(random_uniform_like(scores, low=1.2e-38)))    # Gumbel noise
        code = ArgMax(scores + temperature * noise, axis=1)
        drawn = Where(arange(S) .== step, Unsqueeze(code, axis=1), drawn)
        step = step + 1
    }
    code = Rearrange(drawn, [N, (rows, columns)], [N, rows, columns])
    img = ImageDecoder(code; width, multipliers, channels, codes, code_dim)
}
```

- **Fidelity:** faithful to Janus-Pro-7B in both directions. The 1B model has
  `dim=2048, layers=24, heads=16, hidden=5632`. Left out: scaling of images, the tokenizer and the
  encoder for codes, which only the training needs.
- **Checked:** with the released weights of Janus-Pro-1B, which has the same layers, against
  `JanusForConditionalGeneration` of `transformers`. For a question about a photo the most probable
  token is the same at all 632 places and the scores agree within 0.024 (values up to 79). Answers
  are equal token by token; one begins "The image shows two cats lying on a pink couch, with a
  remote control and". Drawing was compared for 3 x 3 codes with the most probable code each: codes
  are equal, pixels agree within 2e-6. With a small random configuration and two texts everything
  agrees too. The 7B weights and a whole drawing of 576 codes were not run through the export.
- **Token numbers:** the defaults are those of the official files. The converted files of
  `transformers` number the special tokens differently.
- **Randomness:** `JanusProPaint` draws every code at random; `temperature=0` takes the most
  probable one.
- **Generation:** `JanusProAnswer` and `JanusProPaint` read everything again for every token instead
  of keeping keys and values.
- **Parameters:** `JanusPro` and `JanusProAnswer` have 7,235,034,112: image encoder 303,688,704,
  connection 20,979,712, language model 6,910,365,696. `JanusProPaint` has 6,634,374,275. The
  released file has 7,420,434,059, also with the unused pooling of SigLIP and the encoder for codes.
- **Std ops:** `PatchEmbed`, `MultiHeadAttention`, `LayerNorm`, `MLP`, `Linear`, `GELU`, `max`,
  `CumSum`, `Where`, `min`, `Unsqueeze`, `arange`, `Gather`, `Rearrange`, `RotaryEmbedding`,
  `ScaledDotProductAttention`, `RotaryCache`, `Expand`, `RMSNorm`, `GatedMLP`, `Conv`, `SiLU`,
  `GroupNorm`, `L2Normalize`, `Embedding`, `Resize`, `Concat`, `full`, `All`, `ArgMax`, `log`,
  `random_uniform_like`.
- **Local layers:** `VisionEncoder`, `TwoLinear`, `Insert`, `Attention`, `Decoder`, `ResidualBlock`,
  `AttentionBlock` and `ImageDecoder`.
- **ONNX:** exports with `sinnd-onnx`, 1,001 nodes for `JanusPro`, 469 for `JanusProAnswer` and 278
  for `JanusProPaint` (the last two with a `Loop` over the tokens). onnxruntime 1.32 draws random
  numbers only up to opset 21. The weights are above 2 GB, so they need `--external-data` or
  `--weights inputs`.

## References

- **Paper:** Chengyue Wu, Xiaokang Chen, Zhiyu Wu, Yiyang Ma, Xingchao Liu, Zizheng Pan, Wen Liu,
  Zhenda Xie, Xingkai Yu, Chong Ruan, Ping Luo, "Janus: Decoupling Visual Encoding for Unified
  Multimodal Understanding and Generation", CVPR 2025. <https://arxiv.org/abs/2410.13848>
- **Paper (Janus-Pro):** Xiaokang Chen, Zhiyu Wu, Xingchao Liu, Zizheng Pan, Wen Liu, Zhenda Xie,
  Xingkai Yu, Chong Ruan, "Janus-Pro: Unified Multimodal Understanding and Generation with Data and
  Model Scaling", 2025. <https://arxiv.org/abs/2501.17811>
- **Code:** <https://github.com/deepseek-ai/Janus>
- **Reference implementation:** `transformers` `JanusForConditionalGeneration` with the weights at
  <https://huggingface.co/deepseek-community/Janus-Pro-7B>; the original ones at
  <https://huggingface.co/deepseek-ai/Janus-Pro-7B>
- **Further reading:** Yiyang Ma et al., "JanusFlow: Harmonizing Autoregression and Rectified Flow
  for Unified Multimodal Understanding and Generation", CVPR 2025,
  <https://arxiv.org/abs/2411.07975>; Peize Sun et al., "Autoregressive Model Beats Diffusion: Llama
  for Scalable Image Generation", 2024, <https://arxiv.org/abs/2406.06525>
