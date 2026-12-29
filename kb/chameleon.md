---
name: Chameleon
authors: [Chameleon Team]
organization: [Meta AI]
published: 2024-05-16
field: multimodal
fields: [language, generative/image]
tags: [transformer, decoder-only, llama, mixed-modal, early-fusion, autoregressive, vq-gan, image-tokens, qk-norm, text-to-image, visual-question-answering]
parameters:
  Chameleon-7B: 7.04B
  Chameleon-34B: 34.3B
license: Chameleon Research License
sinnd: faithful
---

# Chameleon

Chameleon treats images like words. A separate network turns every image into 1,024 tokens, and one
language model, trained from scratch, reads and writes texts and images in any order. The paper
shows how to keep such a training stable at 34 billion parameters.

## Purpose and applications

Most models for images and text are built from parts for each. They can read images or draw them,
but hardly write a document in which both alternate. Chameleon has a single vocabulary for both, and
a single loss.

It answers questions about images, writes captions and text, and in the version of the paper also
draws images within an answer. The published models are for research, and their drawing was switched
off.

## Key innovations

- **Early fusion at scale** (§2): images become tokens before the first layer, and all weights serve
  both kinds of data.
- **Stable training** (§2.3): text and images raise the size of the numbers in turns until the
  training diverges. Normalized queries and keys keep the attention in bounds. The 7B model also
  needs dropout, the 34B model a normalization after each layer.

## Architecture

Reference variant: Chameleon-7B. `T` is the length of text and images together.

| Stage | Operation | Output shape |
|---|---|---|
| Image | 512 x 512 pixels between -1 and 1 | `[N, V, 3, 512, 512]` |
| Image tokens | encoder of a [VQGAN](vqgan.md), nearest of 8,192 vectors | `[N, V, 32, 32]` |
| Text with images | each image is a mark for its begin, 1,024 tokens and a mark for its end | `[N, T]` |
| Language model | 32 blocks of LLaMA 2 with normalized queries and keys, 32 heads | `[N, T, 4096]` |
| Scores | linear, for texts and images alike | `[N, T, 65536]` |
| Drawn image | decoder of the VQGAN from 1,024 tokens | `[N, 3, 512, 512]` |

The **vocabulary** of 65,536 tokens contains the 8,192 image codes: code `c` is token `4 + c`.

The **normalization of queries and keys** works on each head of 128 numbers. Scale and shift are
shared by all heads that were trained on the same GPU: all in the 7B model, a quarter of them in the
34B model.

The **34B model** normalizes the output of attention and feed-forward network instead of the input,
and its 64 heads share 8 keys and values.

**Images are drawn** token by token. A second pass sees only the begin of the image, and the scores
are moved away from it by a factor of 3. If the text contains images, the official code adds a third
pass that sees only these, with a factor of 1.2.

## Features

- **Input:** text and images in any order, 512 x 512 pixels each.
- **Output:** text; images only in the version of the paper.
- **Context:** 4,096 tokens, so at most three images with text.
- **Checkpoints:** 7B and 34B (published as 30B), after a request to Meta.
- **Drawing restored:** Anole retrained only the scores of the image tokens, with 5,859 images in
  about 30 minutes on 8 GPUs, and draws again.

## Compute and data

- **Training data:** 2.9 trillion tokens of text, 1.5 trillion from 1.4 billion pairs of image and
  text, 0.4 trillion from documents with both; 9.2 trillion tokens in 2.1 passes. Then 1.8 million
  examples of instructions.
- **Training cost:** 856,481 GPU hours for 7B on 1,024 A100, 4,282,407 for 34B on 3,072.
- **Results, images (34B):** COCO captions 120.2 CIDEr with 2 examples, 140.8 after fine-tuning for
  the task; VQAv2 66.0% with 2 examples, 69.6% after fine-tuning.
- **Results, text (7B / 34B):** HellaSwag 74.2 / 82.7%, GSM8K 41.6 / 61.4%; Llama 2 34B has 83.3 and
  42.2%.
- **Human comparison:** answers with text and images were preferred to those of Gemini Pro in 60.4%
  and of GPT-4V in 51.6% of the cases, ties counted half. Both rivals got images from DALL-E 3.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Chameleon-34B | 2024 | 48 blocks of width 8,192, normalization after the layers, no dropout | — |
| Anole | 2024 | Chameleon-7B that draws images again | — |
| MoMa | 2024 | mixture of experts, separate for text and images | — |
| Transfusion | 2024 | images stay continuous and are drawn by diffusion | [Transfusion](transfusion.md) |
| Janus | 2024 | another encoder for reading images than for drawing them | [Janus](janus.md) |
| Emu3 | 2024 | only discrete tokens as well, also for videos | — |

## Lineage

- **Predecessors:** [LLaMA](llama.md) (language model), Make-A-Scene and [VQGAN](vqgan.md) (image
  tokens), [DALL-E](dall-e.md) (images after text in one sequence), CM3 and CM3Leon (documents of
  text and images).
- **Successors:** Anole, MoMa; [Llama 4](llama-4.md) keeps the early fusion, but reads continuous
  patches.

## Strengths and weaknesses

### Strengths

- Texts and images in any order, read and written by one simple model.
- As good at text as Llama 2 of the same size, or better.
- The recipe for stable training helps other models with several kinds of data.

### Weaknesses

- The tokenizer loses detail, most of all text in images, which bounds the reading of documents.
- 1,024 tokens per image fill the context quickly and make drawing slow.
- Weaker at understanding images than models with a CLIP encoder: 69.6% on VQAv2 against 80.0% of
  [LLaVA](llava.md)-1.5 13B.
- Published without drawing and under a license for research only.

## SiNND

```sinnd
import std.nn

# --- images as tokens ---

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

layer Middle(x: [N, C, H, W]) -> (y: [N, C, H, W]) {
    """The blocks at the lowest resolution, the only ones with attention."""
    y = ResidualBlock(AttentionBlock(ResidualBlock(x)))
}

layer ImageEncoder(img: [N, 3, H, W]; width: int, multipliers: (int...), channels: int, codes: int)
    -> (code: [N, H / 2^(len(multipliers) - 1), W / 2^(len(multipliers) - 1)]) {
    """Encoder of a VQGAN. Every place of the map becomes the number of the nearest codebook vector."""
    param codebook: [codes, channels]
    x = Conv(img, out=width, kernel=3, pad=:same)
    for (i, m) in enumerate(multipliers) {
        for j in 0:2 {
            x = ResidualBlock(x, out=m * width)
        }
        if i < len(multipliers) - 1 {
            x = Conv(Pad(x, pads=(0, 0, 0, 0, 0, 0, 1, 1)), out=m * width, kernel=3, stride=2)
        }
    }
    x = Conv(SiLU(GroupNorm(Middle(x), groups=32, eps=1e-6)), out=channels, kernel=3, pad=:same)
    z = Rearrange(Conv(x, out=channels, kernel=1), [N, C, h, w], [N, h, w, C])
    distance = Sum(z .* z, axes=(3,), keepdims=true) .+ Sum(codebook .* codebook, axes=(1,)) .- 2.0 * (z * codebook')
    code = ArgMin(distance, axis=3)
}

layer ImageDecoder(@dtype(:int64) code: [N, h, w]; width: int, multipliers: (int...), channels: int, codes: int)
    -> (img: [N, 3, h * 2^(len(multipliers) - 1), w * 2^(len(multipliers) - 1)]) {
    """Decoder of the VQGAN: codebook vectors to pixels between -1 and 1."""
    let last = len(multipliers) - 1
    z = Rearrange(Embedding(code; num=codes, dim=channels), [N, h, w, C], [N, C, h, w])
    x = Conv(Conv(z, out=channels, kernel=1), out=multipliers[last] * width, kernel=3, pad=:same)
    x = Middle(x)
    for i in 0:last + 1 {
        for j in 0:3 {
            x = ResidualBlock(x, out=multipliers[last - i] * width)
        }
        if i < last {
            x = Conv(Resize(x, scale=(2, 2)), out=multipliers[last - i] * width, kernel=3, pad=:same)
        }
    }
    img = Conv(SiLU(GroupNorm(x, groups=32, eps=1e-6)), out=3, kernel=3, pad=:same)
}

# --- the language model over text and images ---

layer HeadNorm(x: [N, T, D]; heads: int, shards: int) -> (y: [N, T, D]) {
    """
    Normalizes every head of the queries or keys on its own. All heads that were trained on the same
    GPU, `heads / shards` in a row, share scale and shift.
    """
    let width = D / heads
    param scale: [shards, 1, width]
    param shift: [shards, 1, width]
    x = LayerNorm(Rearrange(x, [N, T, (shards, h, width)], [N, T, shards, h, width]), affine=false)
    y = Rearrange(x .* scale .+ shift, [N, T, shards, h, width], [N, T, (shards, h, width)])
}

layer Attention(x: [N, T, D], c: [N, T, R], s: [N, T, R]; heads: int, kv_heads: int, shards: int) -> (y: [N, T, D]) {
    """Causal attention of LLaMA with normalized queries and keys."""
    let width = D / heads
    q = HeadNorm(Linear(x, out=D, use_bias=false); heads, shards)
    k = HeadNorm(Linear(x, out=kv_heads * width, use_bias=false); heads=kv_heads, shards)
    v = Linear(x, out=kv_heads * width, use_bias=false)
    q = RotaryEmbedding(q, c, s; heads, interleaved=true)
    k = RotaryEmbedding(k, c, s; heads=kv_heads, interleaved=true)
    y = Linear(ScaledDotProductAttention(q, k, v; heads, kv_heads, causal=true), out=D, use_bias=false)
}

layer Decoder(x: [N, T, D]; layers: int, heads: int, kv_heads: int, hidden: int, shards: int, norm_after: bool)
    -> (y: [N, T, D]) {
    """`norm_after`: the 34B model normalizes the output of attention and feed-forward network, not the input."""
    (c, s) = RotaryCache(Expand(arange(T, step=1.0), [N, T]); dim=D / heads)
    for i in 0:layers {
        if norm_after {
            x = x + RMSNorm(Attention(x, c, s; heads, kv_heads, shards))
            x = x + RMSNorm(GatedMLP(x; hidden))
        } else {
            x = x + Attention(RMSNorm(x), c, s; heads, kv_heads, shards)
            x = x + GatedMLP(RMSNorm(x); hidden)
        }
    }
    y = RMSNorm(x)
}

layer Insert(@dtype(:int64) ids: [N, T], @dtype(:int64) code: [N, S]; image: int) -> (tokens: [N, T]) {
    """Replaces the marks <image> by the tokens of the images in order."""
    here = ids .== image
    number = min(max(CumSum(Where(here, 1, 0), axis=1) - 1, 0), S - 1)
    tokens = Where(here, GatherElements(code, number, axis=1), ids)
}

layer Draw(scores: [N, V]; temperature: float, top_p: float) -> (token: [N]) {
    """Draws one of the most probable tokens that together reach the probability `top_p`."""
    (p, order) = TopK(Softmax(scores / temperature), k=V)
    noise = -log(-log(random_uniform_like(p, low=1.2e-38)))             # Gumbel noise
    best = ArgMax(Where(CumSum(p, axis=1) - p .< top_p, log(p), -inf) + noise, axis=1, keepdims=true)
    token = GatherElements(order, best, axis=1)[:, 0]
}

model Chameleon(images: [N, V, 3, H, W], @dtype(:int64) ids: [N, T]; vocab: int = 65536, dim: int = 4096,
                layers: int = 32, heads: int = 32, kv_heads: int = 32, hidden: int = 11008, shards: int = 1,
                norm_after: bool = false, width: int = 128, multipliers: (int...) = (1, 1, 2, 2, 4),
                channels: int = 256, codes: int = 8192, first: int = 4, image: int = 8711)
    -> (logits: [N, T, vocab]) {
    """
    Chameleon 7B: `logits[:, t]` scores the token after `ids[:, t]`, which may be text or part of an
    image. In `ids` every image is <racm3:break>, 1024 times <image> and <eoss>; its code `c` is
    the token `first + c`.
    """
    param words: [vocab, dim]
    code = ImageEncoder(Rearrange(images, [N, V, C, H, W], [(N, V), C, H, W]); width, multipliers, channels, codes)
    tokens = Insert(ids, first + Rearrange(code, [(N, V), h, w], [N, (V, h, w)]); image)
    y = Decoder(Gather(words, tokens); layers, heads, kv_heads, hidden, shards, norm_after)
    logits = Linear(y, out=vocab, use_bias=false)
}

model ChameleonAnswer(images: [N, V, 3, H, W], @dtype(:int64) prompt: [N, P]; vocab: int = 65536,
                      dim: int = 4096, layers: int = 32, heads: int = 32, kv_heads: int = 32,
                      hidden: int = 11008, shards: int = 1, norm_after: bool = false, width: int = 128,
                      multipliers: (int...) = (1, 1, 2, 2, 4), channels: int = 256, codes: int = 8192,
                      first: int = 4, image: int = 8711, text: int = 16384, eos: int = 2, penalty: float = 1.2,
                      temperature: float = 0.7, top_p: float = 0.9, max_new: int = 256)
    -> (output: [N, P + max_new]) {
    """
    Continues a text with images by text, up to </s> or `max_new` tokens. `penalty` lowers the
    scores of tokens that occurred before. Tokens before `text` are images and marks, never drawn.
    """
    param words: [vocab, dim]
    let decoder = Decoder(; layers, heads, kv_heads, hidden, shards, norm_after)
    let head = Linear(; out=vocab, use_bias=false)
    code = ImageEncoder(Rearrange(images, [N, V, C, H, W], [(N, V), C, H, W]); width, multipliers, channels, codes)
    start = Insert(prompt, first + Rearrange(code, [(N, V), h, w], [N, (V, h, w)]); image)
    tokens = Concat(start, Expand(arange(eos + 1, start=eos), [N, max_new]), axis=1)
    word = arange(vocab)
    barred = (word .< text) .& (word .!= eos)
    used = Any(Unsqueeze(start, axis=2) .== word; axes=(1,))
    ended = full([N], false)
    step = arange(P + 1, start=P)
    while !All(ended), max=max_new {
        # the causal decoder reads everything again instead of keeping its keys and values
        scores = head(Gather(decoder(Gather(words, tokens)), step[0] - 1, axis=1))
        scores = Where(used, Where(scores .> 0.0, scores / penalty, scores * penalty), scores)
        token = Where(ended, eos, Draw(Where(barred, -inf, scores); temperature, top_p))
        tokens = Where(arange(P + max_new) .== step, Unsqueeze(token, axis=1), tokens)
        used = used .| (word .== Unsqueeze(token, axis=1))
        ended = ended .| (token .== eos)
        step = step + 1
    }
    output = tokens
}

model ChameleonPaint(@dtype(:int64) prompt: [N, P]; vocab: int = 65536, dim: int = 4096, layers: int = 32,
                     heads: int = 32, kv_heads: int = 32, hidden: int = 11008, shards: int = 1,
                     norm_after: bool = false, width: int = 128, multipliers: (int...) = (1, 1, 2, 2, 4),
                     channels: int = 256, codes: int = 8192, first: int = 4, rows: int = 32,
                     columns: int = 32, bos: int = 0, begin: int = 8197, guidance: float = 3.0,
                     temperature: float = 0.7, top_p: float = 0.9)
    -> (img: [N, 3, rows * 2^(len(multipliers) - 1), columns * 2^(len(multipliers) - 1)], code: [N, rows, columns]) {
    """
    Draws an image for a text, token by token. `prompt` ends with <racm3:break>, which begins an
    image. A second pass knows only the image so far, and `guidance` moves the scores away from it.
    """
    let S = rows * columns
    param words: [vocab, dim]
    let decoder = Decoder(; layers, heads, kv_heads, hidden, shards, norm_after)
    let head = Linear(; out=vocab, use_bias=false)
    empty = Concat(Expand(arange(bos + 1, start=bos), [N, 1]), Expand(arange(begin + 1, start=begin), [N, 1]), axis=1)
    drawn = Expand(arange(first + 1, start=first), [N, S])
    step = arange(1)
    while All(step .< S), max=S {
        # the causal decoder reads everything again instead of keeping its keys and values
        a = Gather(decoder(Gather(words, Concat(prompt, drawn, axis=1))), step[0] + P - 1, axis=1)
        b = Gather(decoder(Gather(words, Concat(empty, drawn, axis=1))), step[0] + 1, axis=1)
        scores = guidance * head(a) + (1.0 - guidance) * head(b)
        token = first + Draw(scores[:, first:first + codes]; temperature, top_p)
        drawn = Where(arange(S) .== step, Unsqueeze(token, axis=1), drawn)
        step = step + 1
    }
    code = Rearrange(drawn - first, [N, (rows, columns)], [N, rows, columns])
    img = ImageDecoder(code; width, multipliers, channels, codes)
}
```

- **Fidelity:** faithful to Chameleon-7B with its image tokenizer, answers with the official default
  settings, and drawing as in the official code for prompts without images. The 34B model has
  `dim=8192, layers=48, heads=64, kv_heads=8, hidden=22016, shards=4, norm_after=true`. Left out:
  scaling of images and the text tokenizer.
- **Checked:** with the released weights of Anole, which is Chameleon-7B with retrained scores for
  the image tokens and, unlike the public files of Chameleon, has the image decoder. The reference
  is `ChameleonForConditionalGeneration` of `transformers`, for the image decoder the layers of the
  official code. For a photo and a request the most probable token is the same at all 1,036 places
  and the scores agree within 9e-5 (values up to 53). With the most probable token at every step the
  answers are equal ("The image shows two cats sleeping on a pink surface"), and so are the codes of
  a drawing of 2 x 2 codes; its pixels agree within 3e-6. The construction of the 34B model agrees
  at a reduced size with random weights. Chameleon's own weights and a whole drawing were not run.
- **Order of the numbers in a head:** the block turns neighbors together, as the official files do.
  The files on Hugging Face have the rows of queries, keys and their normalization in another order.
- **Generation:** `ChameleonAnswer` and `ChameleonPaint` read everything again for every token
  instead of keeping keys and values.
- **Parameters:** `Chameleon` and `ChameleonAnswer` have 7,042,516,736: language model
  7,013,158,912, image encoder 29,357,824. `ChameleonPaint` has 7,054,616,707 with the decoder
  instead. For 34B, `Chameleon` has 34,322,880,256; the file on Hugging Face repeats the scales of
  the heads and has a layer of the decoder more.
- **Std ops:** `Conv`, `SiLU`, `GroupNorm`, `Rearrange`, `MultiHeadAttention`, `Pad`, `Sum`,
  `ArgMin`, `Embedding`, `Resize`, `LayerNorm`, `Linear`, `RotaryEmbedding`,
  `ScaledDotProductAttention`, `RotaryCache`, `Expand`, `arange`, `RMSNorm`, `GatedMLP`, `min`,
  `max`, `CumSum`, `Where`, `GatherElements`, `TopK`, `Softmax`, `log`, `random_uniform_like`,
  `ArgMax`, `Gather`, `Concat`, `Any`, `Unsqueeze`, `full`, `All`.
- **Local layers:** `ResidualBlock`, `AttentionBlock`, `Middle`, `ImageEncoder`, `ImageDecoder`,
  `HeadNorm`, `Attention`, `Decoder`, `Insert` and `Draw`.
- **ONNX:** exports with `sinnd-onnx`, 1,545 nodes for `Chameleon`, 308 for `ChameleonAnswer` and
  223 for `ChameleonPaint` (the last two with a `Loop` over the tokens). onnxruntime 1.32 draws
  random numbers only up to opset 21. The weights are above 2 GB, so they need `--external-data` or
  `--weights inputs`.

## References

- **Paper:** Chameleon Team, "Chameleon: Mixed-Modal Early-Fusion Foundation Models", 2024.
  <https://arxiv.org/abs/2405.09818>
- **Code:** <https://github.com/facebookresearch/chameleon>
- **Reference implementation:** `transformers` `ChameleonForConditionalGeneration` with the weights
  at <https://huggingface.co/facebook/chameleon-7b>
- **Further reading:** Ethan Chern et al., "ANOLE: An Open, Autoregressive, Native Large Multimodal
  Models for Interleaved Image-Text Generation", 2024, <https://arxiv.org/abs/2407.06135>; Xi
  Victoria Lin et al., "MoMa: Efficient Early-Fusion Pre-training with Mixture of Modality-Aware
  Experts", 2024, <https://arxiv.org/abs/2407.21770>; Oran Gafni et al., "Make-A-Scene: Scene-Based
  Text-to-Image Generation with Human Priors", ECCV 2022, <https://arxiv.org/abs/2203.13131>;
  Xinlong Wang et al., "Emu3: Next-Token Prediction is All You Need", 2024,
  <https://arxiv.org/abs/2409.18869>
