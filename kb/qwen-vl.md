---
name: Qwen-VL
aliases: [Qwen2-VL, Qwen2.5-VL, Qwen3-VL]
authors: [Jinze Bai, Shuai Bai, Shusheng Yang, Shijie Wang, Sinan Tan, et al.]
organization: [Alibaba Group]
published: 2023-08-24
field: multimodal
fields: [language, vision/video]
tags: [transformer, vision-language, vision-transformer, qwen, window-attention, rotary-embedding, m-rope, dynamic-resolution, grounding, ocr, video, agent]
parameters:
  Qwen-VL: 9.6B
  Qwen2-VL-2B: 2.21B
  Qwen2.5-VL-3B: 3.75B
  Qwen2.5-VL-7B: 8.29B
  Qwen2.5-VL-72B: 73.4B
  Qwen3-VL-2B: 2.13B
  Qwen3-VL-8B: 8.77B
license: Apache-2.0 (Qwen2.5-VL 7B and 32B, Qwen3-VL), Qwen Research License (Qwen2.5-VL 3B), Qwen License (Qwen2.5-VL 72B)
sinnd: faithful
---

# Qwen-VL

Qwen-VL adds images, and later videos, to the language models of the Qwen family. Since Qwen2-VL,
images keep their size: a larger image gives more tokens, and rotary positions with a time, a row
and a column tell the language model where each token belongs. The models read documents, find
objects and operate the screens of computers and phones.

## Purpose and applications

Many models for images and text scale every image to a small square. Small print and details are
lost, and the model can name an object but not say where it is. Qwen-VL was trained from the start
to read text in images and to give and understand boxes.

The later versions read documents of any format, charts and tables, answer questions about videos of
up to hours, point at objects, and act as agents that see a screen and return the next click.

## Key innovations

- **Boxes as text** (Qwen-VL, §2.2): coordinates are ordinary numbers in the text, marked by special
  tokens.
- **Any resolution** (Qwen2-VL, §2.1): rotary positions for rows and columns replace the learned
  positions of the image encoder. The number of tokens follows the size of the image.
- **Multimodal rotary positions**, M-RoPE (Qwen2-VL, §2.1): every head is divided into parts that
  turn with the time, the row and the column of a token.
- **Real time** (Qwen2.5-VL, §2.1.3): the time positions count in seconds instead of frames, so the
  model knows how fast a video runs.
- **Attention in windows** (Qwen2.5-VL, §2.1.1): 28 of the 32 blocks of the image encoder compare
  only patches within a window, so the cost grows linearly with the size of the image in them.

## Architecture

Reference variant: Qwen2.5-VL 7B. `V` images of `H` x `W` pixels belong to a text of `T` tokens. `S`
is the number of image tokens, one per 28 x 28 pixels.

| Stage | Operation | Output shape |
|---|---|---|
| Image | sides rounded to multiples of 28; given as two equal frames | `[N, V, 2, 3, H, W]` |
| Patches | 2 frames x 14 x 14 pixels, convolution | `[N V, H/14 W/14, 1280]` |
| Image encoder | 32 blocks with 16 heads; windows of 8 x 8 patches, but all patches in blocks 8, 16, 24 and 32 | `[N V, H/14 W/14, 1280]` |
| Merging | normalization, 2 x 2 patches together, linear, GELU, linear | `[N, S, 3584]` |
| Text | word vectors; the marks `<\|image_pad\|>` are replaced by the image tokens | `[N, T, 3584]` |
| Language model | Qwen2.5 7B: 28 blocks, 28 heads for queries, 4 for keys and values | `[N, T, 3584]` |
| Scores | linear | `[N, T, 152064]` |

The **image encoder** was built like a language model and trained from scratch: RMSNorm, SwiGLU,
rotary positions. Half of each head turns with the row of a patch, the other half with its column.
Windows at the border may be smaller.

**Positions in the language model:** of the 64 angles of a head, 16 belong to the time, 24 to the
row and 24 to the column. In text all three are equal, which is ordinary rotary attention. An image
of `h` x `w` tokens takes the positions from `p` to `p + h - 1` and `p + w - 1`, and the text goes
on at `p + max(h, w)`.

A **video** is read in pairs of frames, each encoded alone. Two time positions make a second.

The **first Qwen-VL** is different: the ViT-bigG of OpenCLIP reads 448 x 448 pixels, and 256 learned
queries condense the image in one attention layer before Qwen 7B.

## Features

- **Input:** any number of images of any size, videos and text; the block takes images of equal
  size. The official code limits a video to 768 frames and 24,576 tokens in the published tests.
- **Output:** text, also boxes and points in pixels of the image, JSON, and documents as HTML with
  positions.
- **Languages:** English and Chinese, and reading of text in many others.
- **Context:** 128,000 positions in Qwen2.5-VL, trained with up to 32,768; 256,000 in Qwen3-VL.
- **Checkpoints:** Qwen2.5-VL with 3B, 7B, 32B and 72B; Qwen3-VL from 2B to 32B and two mixtures of
  experts, each with and without reasoning.

## Compute and data

- **Training data, Qwen-VL:** 1.4 billion pairs of image and text, left of 5 billion after cleaning;
  then seven tasks at once, then 350,000 conversations.
- **Training data, Qwen2.5-VL:** about 4 trillion tokens: 1.5 for the image encoder alone, 2 for the
  whole model and 0.6 with long sequences; then 2 million instructions and preferences.
- **Results, Qwen-VL:** VQAv2 79.5%, TextVQA 63.8%, DocVQA 65.1%, RefCOCO 89.4%.
- **Results, Qwen2.5-VL (3B / 7B / 72B):** MMMU 53.1 / 58.6 / 70.2%, MathVista 62.3 / 68.2 / 74.8%,
  DocVQA 93.9 / 95.7 / 96.4%, ChartQA 84.0 / 87.3 / 89.5%, RefCOCO 89.1 / 90.0 / 92.7%, Video-MME
  without subtitles 61.5 / 65.1 / 73.3%.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Qwen-VL | 2023 | fixed size, 256 learned queries as in [BLIP-2](blip-2.md) but in one layer, Qwen 7B | — |
| Qwen2-VL | 2024 | any size, M-RoPE, 2 x 2 patches per token; image encoder of 675M with LayerNorm and full attention; 2B, 7B, 72B | — |
| Qwen2.5-VL 3B | 2025 | 36 blocks of width 2,048, 16 heads, scores from the word vectors | — |
| Qwen2.5-VL 72B | 2025 | 80 blocks of width 8,192, 64 heads | — |
| Qwen3-VL | 2025 | SigLIP 2 as image encoder with 16 x 16 pixels per patch; its states from three depths are added to the first three blocks of Qwen3; time, row and column alternate within a head; times of a video as text | — |
| Qwen3-VL 30B-A3B, 235B-A22B | 2025 | mixture of experts | [Qwen3](qwen3.md) |

## Lineage

- **Predecessors:** [CLIP](clip.md) (image encoder), [Qwen](qwen.md) (language model),
  [BLIP-2](blip-2.md) and [Flamingo](flamingo.md) (learned queries), [LLaVA](llava.md) (image
  patches as tokens of the text).
- **Successors:** Qwen2.5-Omni and Qwen3-Omni (sound in and out). Qwen-Image, a relative of
  [FLUX](flux.md), uses Qwen2.5-VL to read the text.

## Strengths and weaknesses

### Strengths

- Small print, long pages and wide screens keep their resolution.
- Strong at documents already with 3 billion parameters.
- Gives places as boxes or points, and times in videos.
- Weights in many sizes, most of them under a free license.

### Weaknesses

- Large images are expensive: a page of 1,680 x 1,176 pixels takes 2,520 tokens.
- The four blocks with full attention still grow with the square of the size of the image.
- Time positions of long videos become large and sparse, which Qwen3-VL gives up for that reason.
- The parameter tables of the reports differ from the published files, see the notes.

## SiNND

```sinnd
import std.nn

layer Attention(x: [N, T, D], c: [N, T, R], s: [N, T, R], mask = nothing; heads: int, kv_heads: int, causal: bool,
                use_bias: bool) -> (y: [N, T, D]) {
    """Attention with rotary positions; several heads may share keys and values."""
    let width = D / heads
    q = RotaryEmbedding(Linear(x, out=D), c, s; heads)
    k = RotaryEmbedding(Linear(x, out=kv_heads * width), c, s; heads=kv_heads)
    v = Linear(x, out=kv_heads * width)
    y = Linear(ScaledDotProductAttention(q, k, v, mask; heads, kv_heads, causal), out=D; use_bias)
}

layer Block(x: [N, T, D], c: [N, T, R], s: [N, T, R], mask = nothing; heads: int, kv_heads: int = heads,
            hidden: int, causal: bool = false, use_bias: bool = false) -> (y: [N, T, D]) {
    """The block of both parts: RMSNorm before attention and before a SwiGLU network."""
    x = x + Attention(RMSNorm(x, eps=1e-6), c, s, mask; heads, kv_heads, causal, use_bias)
    y = x + GatedMLP(RMSNorm(x, eps=1e-6); hidden, use_bias)
}

layer VisionEncoder(images: [N, V, F, 3, H, W]; dim: int, frames: int, patch: int, merge: int, window: int,
                    width: int, layers: int, heads: int, hidden: int, full_every: int)
    -> (y: [N, V * (F / frames) * (H / (patch * merge)) * (W / (patch * merge)), dim]) {
    """
    Vision transformer for images of any size. A patch spans `frames` frames, and only patches of
    the same frames see each other: in most blocks those of a window of `window` x `window`
    patches, in every `full_every`-th block all of them. Half of every head turns with the row of
    the patch, the other half with its column. At the end `merge` x `merge` patches become one token.
    """
    let G = F / frames
    let h = H / (patch * merge)
    let w = W / (patch * merge)
    let P = h * merge * w * merge
    let a = merge
    let b = merge
    x = Rearrange(images, [N, V, F, C, H, W], [(N, V), C, F, H, W])
    x = Conv(x, out=width, kernel=(frames, patch, patch), stride=(frames, patch, patch), use_bias=false)
    x = Rearrange(x, [(N, V), width, G, rows, columns], [(N, V, G), (rows, columns), width])
    row = FloorDiv(arange(P), w * merge)
    column = Mod(arange(P), w * merge)
    let B = N * V * G
    (c1, s1) = RotaryCache(Expand(row, [B, P]); dim=width / heads / 2)
    (c2, s2) = RotaryCache(Expand(column, [B, P]); dim=width / heads / 2)
    c = Concat(c1, c2, axis=2)
    s = Concat(s1, s2, axis=2)
    place = FloorDiv(row, window) * w * merge + FloorDiv(column, window)
    mask = Where(Unsqueeze(place, axis=1) .== place, 0.0, -inf)
    for i in 0:layers {
        if (i + 1) % full_every == 0 {
            x = Block(x, c, s; heads, hidden, use_bias=true)
        } else {
            x = Block(x, c, s, mask; heads, hidden, use_bias=true)
        }
    }
    x = Rearrange(RMSNorm(x, eps=1e-6), [(N, V, G), (h, a, w, b), width], [N, (V, G, h, w), (a, b, width)])
    y = Linear(GELU(Linear(x, out=merge^2 * width)), out=dim)
}

layer Insert(words: [N, T, D], visual: [N, S, D], here: [N, T], seen: [N, T]) -> (y: [N, T, D]) {
    """Replaces the vectors of the marks `here` by the image tokens in order; `seen` counts the marks before."""
    row = min(seen, S - 1) .+ Unsqueeze(arange(N) * S, axis=1)
    y = Where(Unsqueeze(here, axis=2), Gather(Rearrange(visual, [N, S, D], [(N, S), D]), row), words)
}

layer Turn(@dtype(:float32) start: [N, T], @dtype(:float32) offset: [N, T]; dim: int, theta: float)
    -> (c: [N, T, dim / 2], s: [N, T, dim / 2]) {
    """Cosines and sines of the rotary angles at the positions `start + offset`."""
    (c, s) = RotaryCache(start + offset; dim, theta)
}

layer Positions(here: [N, T], seen: [N, T]; grid: (int...), interval: float, dim: int, theta: float,
                sections: (int...)) -> (c: [N, T, R], s: [N, T, R]) {
    """
    Multimodal rotary positions: every token has a time, a row and a column, which turn different
    parts of every head. For words all three are equal. The tokens of an image count from the
    position that the next word would have, and the text goes on after the larger side of the image.
    """
    let (G, h, w) = grid
    let R = dim / 2
    let (a, b, _) = sections
    start = arange(T) .- seen + FloorDiv(seen, G * h * w) * max(h, w)
    n = Where(here, Mod(seen, G * h * w), 0)
    time = Gather(floor(arange(G, step=1.0) * interval), FloorDiv(n, h * w))
    (c0, s0) = Turn(start, time; dim, theta)
    (c1, s1) = Turn(start, Mod(FloorDiv(n, w), h); dim, theta)
    (c2, s2) = Turn(start, Mod(n, w); dim, theta)
    c = Concat(c0[:, :, 0:a], c1[:, :, a:a + b], c2[:, :, a + b:R], axis=2)
    s = Concat(s0[:, :, 0:a], s1[:, :, a:a + b], s2[:, :, a + b:R], axis=2)
}

layer Decoder(@dtype(:int64) ids: [N, T], visual: [N, S, D], words: [V, D]; grid: (int...), layers: int,
              heads: int, kv_heads: int, hidden: int, theta: float, sections: (int...), interval: float,
              image: int, video: int) -> (y: [N, T, D]) {
    """Qwen2.5 reads the text, in which every mark for an image or a video stands for one image token."""
    here = (ids .== image) .| (ids .== video)
    count = Where(here, 1, 0)
    seen = CumSum(count, axis=1) - count
    x = Insert(Gather(words, ids), visual, here, seen)
    (c, s) = Positions(here, seen; grid, interval, dim=D / heads, theta, sections)
    for i in 0:layers {
        x = Block(x, c, s; heads, kv_heads, hidden, causal=true)
    }
    y = RMSNorm(x, eps=1e-6)
}

model QwenVL(images: [N, V, F, 3, H, W], @dtype(:int64) ids: [N, T]; vocab: int = 152064, dim: int = 3584,
             layers: int = 28, heads: int = 28, kv_heads: int = 4, hidden: int = 18944,
             theta: float = 1000000.0, sections: (int...) = (16, 24, 24), frames: int = 2,
             patch: int = 14, merge: int = 2, window: int = 8, width: int = 1280,
             vision_layers: int = 32, vision_heads: int = 16, vision_hidden: int = 3420,
             full_every: int = 8, interval: float = 2.0, image: int = 151655, video: int = 151656)
    -> (logits: [N, T, vocab]) {
    """
    Qwen2.5-VL 7B: `logits[:, t]` scores the token after `ids[:, t]`. In `ids` a mark stands for
    every 28x28 pixels of an image, or of two frames of a video.

    Args:
        images: `V` images per text, given as two equal frames, or videos of `F` frames.
        interval: distance of two pairs of frames in time positions, two per second.
    """
    let grid = (F / frames, H / (patch * merge), W / (patch * merge))
    param words: [vocab, dim]
    visual = VisionEncoder(images; dim, frames, patch, merge, window, width, layers=vision_layers,
                           heads=vision_heads, hidden=vision_hidden, full_every)
    y = Decoder(ids, visual, words; grid, layers, heads, kv_heads, hidden, theta, sections, interval, image, video)
    logits = Linear(y, out=vocab, use_bias=false)
}

model QwenVLGenerate(images: [N, V, F, 3, H, W], @dtype(:int64) prompt: [N, P]; vocab: int = 152064,
                     dim: int = 3584, layers: int = 28, heads: int = 28, kv_heads: int = 4,
                     hidden: int = 18944, theta: float = 1000000.0, sections: (int...) = (16, 24, 24),
                     frames: int = 2, patch: int = 14, merge: int = 2, window: int = 8, width: int = 1280,
                     vision_layers: int = 32, vision_heads: int = 16, vision_hidden: int = 3420,
                     full_every: int = 8, interval: float = 2.0, image: int = 151655,
                     video: int = 151656, eos: int = 151645, pad: int = 151643,
                     penalty: float = 1.05, max_new: int = 128) -> (output: [N, P + max_new]) {
    """
    Answers the last request of the conversation `prompt` with the most probable tokens, up to
    <|im_end|> or `max_new` tokens. `penalty` lowers the scores of all tokens that occurred before.
    """
    let grid = (F / frames, H / (patch * merge), W / (patch * merge))
    param words: [vocab, dim]
    let decoder = Decoder(; grid, layers, heads, kv_heads, hidden, theta, sections, interval, image, video)
    let head = Linear(; out=vocab, use_bias=false)
    visual = VisionEncoder(images; dim, frames, patch, merge, window, width, layers=vision_layers,
                           heads=vision_heads, hidden=vision_hidden, full_every)
    tokens = Concat(prompt, Expand(arange(pad + 1, start=pad), [N, max_new]), axis=1)
    used = Any(Unsqueeze(prompt, axis=2) .== arange(vocab); axes=(1,))
    ended = full([N], false)
    step = arange(P + 1, start=P)
    while !All(ended), max=max_new {
        # the causal decoder reads everything again instead of keeping its keys and values
        scores = head(Gather(decoder(tokens, visual, words), step[0] - 1, axis=1))
        scores = Where(used, Where(scores .> 0.0, scores / penalty, scores * penalty), scores)
        token = Where(ended, pad, ArgMax(scores, axis=-1))
        tokens = Where(arange(P + max_new) .== step, Unsqueeze(token, axis=1), tokens)
        used = used .| (arange(vocab) .== Unsqueeze(token, axis=1))
        ended = ended .| (token .== eos) .| (token .== pad)
        step = step + 1
    }
    output = tokens
}
```

- **Fidelity:** faithful to Qwen2.5-VL 7B. The 3B model has
  `dim=2048, layers=36, heads=16, kv_heads=2, hidden=11008, vocab=151936` and takes the scores from
  the word vectors. Left out: scaling of images, choice of frames, tokenizer, padding and images of
  different sizes in one text.
- **Images and videos:** `images` has `V` images or videos per text. For a video, `interval` is
  twice the number of seconds from one pair of frames to the next.
- **Checked:** with the released weights of Qwen2.5-VL 3B, which has the same layers, against
  `Qwen2_5_VLForConditionalGeneration` of `transformers`. For a request about a photo of 448 x 336
  pixels the most probable token is the same everywhere and the scores agree within 0.019 (values up
  to 40). Both answer "Two cats laying on a pink couch with remote controls.", and answers about a
  short video made of two photos are equal too. With a small random configuration, two images per
  text at different places and a video with another speed agree within 3e-5. The 7B weights were not
  run.
- **Published sizes:** the report gives 3,456 hidden units in the image encoder, 4,864 in the
  language model of 3B and 151,646 tokens. The files have 3,420, 11,008, and 151,936 or 152,064, and
  the block follows the files.
- **Generation:** `QwenVLGenerate` lowers the scores of tokens that occurred before by the factor
  1.05 and takes the best one, as the published settings do in effect. It reads everything again for
  every token instead of keeping keys and values.
- **Parameters:** 8,292,166,656, as in the released file: image encoder with merging 676,550,144,
  language model 7,615,616,512.
- **Std ops:** `RotaryEmbedding`, `Linear`, `ScaledDotProductAttention`, `RMSNorm`, `GatedMLP`,
  `Rearrange`, `Conv`, `FloorDiv`, `arange`, `Mod`, `RotaryCache`, `Expand`, `Concat`, `Where`,
  `Unsqueeze`, `GELU`, `min`, `Gather`, `max`, `floor`, `CumSum`, `Any`, `full`, `All`, `ArgMax`.
- **Local layers:** `Attention`, `Block`, `VisionEncoder`, `Insert`, `Turn`, `Positions` and
  `Decoder`.
- **ONNX:** exports with `sinnd-onnx`, 1,559 nodes for `QwenVL` and 913 for `QwenVLGenerate` (a
  `Loop` over the tokens). The weights are above 2 GB, so they need `--external-data` or
  `--weights inputs`.

## References

- **Paper:** Jinze Bai, Shuai Bai, Shusheng Yang, Shijie Wang, Sinan Tan, Peng Wang, Junyang Lin,
  Chang Zhou, Jingren Zhou, "Qwen-VL: A Versatile Vision-Language Model for Understanding,
  Localization, Text Reading, and Beyond", 2023. <https://arxiv.org/abs/2308.12966>
- **Paper (Qwen2-VL):** Peng Wang et al., "Qwen2-VL: Enhancing Vision-Language Model's Perception of
  the World at Any Resolution", 2024. <https://arxiv.org/abs/2409.12191>
- **Paper (Qwen2.5-VL):** Shuai Bai et al., "Qwen2.5-VL Technical Report", 2025.
  <https://arxiv.org/abs/2502.13923>
- **Paper (Qwen3-VL):** Shuai Bai et al., "Qwen3-VL Technical Report", 2025.
  <https://arxiv.org/abs/2511.21631>
- **Code:** <https://github.com/QwenLM/Qwen-VL> and <https://github.com/QwenLM/Qwen3-VL>
- **Reference implementation:** `transformers` `Qwen2_5_VLForConditionalGeneration` with the weights
  at <https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct>
