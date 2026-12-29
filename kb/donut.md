---
name: Donut
aliases: [Document Understanding Transformer]
authors: [Geewook Kim, Teakgyu Hong, Moonbin Yim, Jeongyeon Nam, Jinyoung Park, et al.]
organization: [NAVER CLOVA, NAVER Search, NAVER AI Lab, Upstage, Tmax, Google, LBox]
published: 2021-11-30
venue: ECCV 2022
field: multimodal
fields: [language, vision/classification]
tags: [transformer, encoder-decoder, swin, document-ai, ocr-free, image-to-text, autoregressive, synthetic-data]
parameters:
  Donut base: 201.9M
  Donut base (without the word table): 143M
license: MIT
sinnd: faithful
---

# Donut

Donut reads a page without a program for text recognition: a Swin Transformer looks at the image and
a small language model writes the wanted information as text that converts to JSON. The same network
with the same loss sorts pages, extracts the fields of receipts and answers questions.

## Purpose and applications

Systems for documents used to consist of two parts: a program finds and reads the text (OCR), then a
model such as [LayoutLM](layoutlm.md) interprets words and boxes. The first part costs time and
money, knows certain languages only, and its errors cannot be repaired by the second. Donut goes
from the pixels to the answer in one network.

It is used for receipts, forms, tickets and business cards, for the classification of scanned pages
and for questions about them. Its architecture also reads scientific papers (Nougat).

## Key innovations

- **Understanding documents without OCR** (§2.2): image encoder and text decoder are trained as one,
  and the decoder learns to read on the way.
- **Every task as text** (§2.2, §2.4): a token at the start names the task; fields are written
  between a start and an end token of their own, which maps to JSON and back.
- **Reading as pre-training** (§2.3): the model writes down all text of a page from top left to
  bottom right.
- **SynthDoG** (§2.3): a generator of artificial pages from photos, paper textures and Wikipedia
  texts, for languages without large collections of scans.

## Architecture

Reference variant: Donut base at its size of the pre-training. `T` is the number of tokens of the
text.

| Stage | Operation | Output shape |
|---|---|---|
| Page | scaled and padded to 2560 x 1920 pixels | `[N, 3, 2560, 1920]` |
| Patches | 4 x 4 pixels, linear, normalized | `[N, 640, 480, 128]` |
| Stage 1 | 2 Swin blocks, 4 heads | `[N, 640, 480, 128]` |
| Stage 2 | 2 x 2 patches joined, 2 blocks, 8 heads | `[N, 320, 240, 256]` |
| Stage 3 | joined, 14 blocks, 16 heads | `[N, 160, 120, 512]` |
| Stage 4 | joined, 2 blocks, 32 heads | `[N, 80, 60, 1024]` |
| Decoder | 4 layers: causal self-attention, attention to the 4,800 places of the page, feed-forward network of 4,096 | `[N, T, 1024]` |
| Scores | product with the word table | `[N, T, 57525]` |

The **encoder** is a [Swin Transformer](swin-transformer.md) with windows of 10 x 10 patches,
shifted by 5 in every second block. It starts from the weights of Swin-B for ImageNet, whose tables
for windows of 12 are interpolated, and has no normalization at its end.

The **decoder** consists of the first 4 layers of a multilingual [BART](bart.md), with a
normalization before every part. The word vectors are multiplied by 32, the square root of the
width, and learned positions are added.

At **use** the text starts with the token of the task, such as `<s_cord-v2>`. The decoder always
takes the most probable token until the end token. Fields without an end token are dropped when the
text is converted.

## Features

- **Input:** one page as an image. The size can be chosen for a task as a multiple of 320 pixels per
  side: smaller is faster, larger is better for small print.
- **Output:** text of up to 1,536 tokens in the base model, 768 in the one for receipts, in the
  structure of the training data.
- **Languages:** English, Chinese, Japanese and Korean in the pre-training.
- **Places:** the attention maps show roughly where a word was read; there are no boxes.
- **Checkpoints:** the pre-trained base model, a smaller preliminary one, and models for receipts
  (CORD), train tickets, classes of pages (RVL-CDIP) and questions (DocVQA).

## Compute and data

- **Training data:** 11 million scanned English pages (IIT-CDIP) whose text a commercial OCR service
  had read, and 2 million artificial pages, 0.5 million for each of the four languages.
- **Training cost:** 200,000 steps with 196 pages on 64 A100 GPUs, 2 to 3 days.
- **Results, page classes (RVL-CDIP):** 95.30% (LayoutLMv2 base: 95.25%).
- **Results, receipts (CORD):** 84.1 F1 of the fields, 90.9 accuracy of the whole structure at 2560
  x 1920 pixels. The released model for 1280 x 960 pixels reaches 91.3.
- **Results, train tickets:** 94.1 F1, 98.7 accuracy.
- **Results, questions (DocVQA, ANLS):** 67.5, below LayoutLMv2 base with 78.1; on handwritten pages
  72.1 against 67.3 for the best LayoutLMv2.
- **Speed:** 0.75 s per page on a P40 GPU for RVL-CDIP, against 1.49 s for LayoutLMv2 with OCR.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Donut proto | 2022 | preliminary model: 2048 x 1536 pixels, windows of 8, encoder with 2, 2, 18 and 2 blocks, only 1.2 million artificial pages; 94.5% on RVL-CDIP | — |
| TrOCR | 2021 | reads a single line of text | [TrOCR](trocr.md) |
| LayoutLM | 2019 | labels the words that an OCR program found | [LayoutLM](layoutlm.md) |
| Pix2Struct | 2022 | learns from screenshots of web pages to write their source; patches keep the aspect ratio | — |
| Nougat | 2023 | writes the pages of scientific papers with formulas and tables as marked-up text; decoder of 10 layers, 350M parameters | — |

## Lineage

- **Predecessors:** [Swin Transformer](swin-transformer.md) (encoder), [BART](bart.md) and mBART
  (decoder), [LayoutLM](layoutlm.md) (the same tasks with OCR); prompts follow [GPT-3](gpt.md).
- **Successors:** Nougat; Pix2Struct compares itself with Donut.

## Strengths and weaknesses

### Strengths

- One network instead of a chain, about twice as fast as LayoutLMv2 with OCR.
- Not limited by the errors and languages of an OCR program; better on handwriting.
- Learns from few examples: with 80 receipts it beats LayoutLMv2 trained on 800.
- Extracts nested structures such as the items of a receipt, not only labels of words.

### Weaknesses

- Misses tiny text; a larger image helps but costs more time.
- Answers questions about printed pages worse than models with OCR.
- Can write text that is not on the page, and gives no boxes to check it.
- Needs fine-tuning for every kind of document.

## SiNND

```sinnd
import std.nn

layer WindowAttention(x: [M, T, D], mask = nothing; heads: int, window: int) -> (y: [M, T, D]) {
    """
    Self-attention among the `T` patches of every window. A learned number per head and relative
    place of two patches is added to the scores.
    """
    param table: [(2window - 1)^2, heads]
    let index = for i in 0:T {
        let row = for j in 0:T {
            let dy = i ÷ window - j ÷ window + window - 1
            let dx = i % window - j % window + window - 1
            yield dy * (2window - 1) + dx
        }
        yield row
    }
    bias = Unsqueeze(Rearrange(Gather(table, const(index)), [Q, K, heads], [heads, Q, K]), axis=0)
    if !isnothing(mask) {
        bias = bias .+ mask
    }
    y = MultiHeadAttention(x; mask=Expand(bias, [M, heads, T, T]), heads)
}

layer Roll(x: [N, H, W, C]; by: int) -> (y: [N, H, W, C]) {
    """Moves the map up and to the left by `by` places; what leaves at one side enters at the other."""
    let (h, w) = (by % H, by % W)
    x = Concat(x[:, h:H], x[:, 0:h], axis=1)
    y = Concat(x[:, :, w:W], x[:, :, 0:w], axis=2)
}

layer SwinBlock(x: [N, H, W, C]; heads: int, window: int, shift: int) -> (y: [N, H, W, C]) {
    """
    Attention within windows of `window` x `window` patches, then a feed-forward network. With
    `shift` the windows lie across the borders of those of the block before.
    """
    let (A, B) = (window, window)
    let (Y, X) = (H / window, W / window)
    h = LayerNorm(x)
    if shift > 0 {
        h = Rearrange(Roll(h, by=shift), [N, (Y, A), (X, B), C], [(N, Y, X), (A, B), C])
        # patches that met only by the roll do not see each other
        row = Where(arange(H) .>= H - window, 1, 0) + Where(arange(H) .>= H - shift, 1, 0)
        col = Where(arange(W) .>= W - window, 1, 0) + Where(arange(W) .>= W - shift, 1, 0)
        part = Rearrange(3 * Unsqueeze(row, axis=1) .+ col, [(Y, A), (X, B)], [(Y, X), (A, B)])
        mask = Where(Unsqueeze(part, axis=1) .== Unsqueeze(part, axis=2), 0.0, -100.0)
        let G = Y * X
        let T = window^2
        mask = Reshape(Expand(mask, [N, G, T, T]), [N * G, 1, T, T])
        h = WindowAttention(h, mask; heads, window)
        h = Roll(Rearrange(h, [(N, Y, X), (A, B), C], [N, (Y, A), (X, B), C]), by=-shift)
    } else {
        h = WindowAttention(Rearrange(h, [N, (Y, A), (X, B), C], [(N, Y, X), (A, B), C]); heads, window)
        h = Rearrange(h, [(N, Y, X), (A, B), C], [N, (Y, A), (X, B), C])
    }
    x = x + h
    y = x + MLP(LayerNorm(x), hidden=4C)
}

layer SwinEncoder(img: [N, 3, H, W]; dim: int, depths: (int...), heads: (int...), window: int)
    -> (memory: [N, _, dim * 2^(len(depths) - 1)]) {
    """
    Swin Transformer without its last normalization: patches of 4 x 4 pixels, and between the
    stages every 2 x 2 patches become one with twice the channels.
    """
    let (h, w) = (H / 4, W / 4)
    x = Rearrange(LayerNorm(PatchEmbed(img; dim, patch=4)), [N, (h, w), dim], [N, h, w, dim])
    for (stage, depth) in enumerate(depths) {
        if stage > 0 {
            let C = dim * 2^(stage - 1)
            let (a, b) = (2, 2)
            x = Rearrange(x, [N, (y, a), (z, b), C], [N, y, z, (b, a, C)])
            x = Linear(LayerNorm(x), out=2C, use_bias=false)
        }
        for i in 0:depth {
            x = SwinBlock(x; heads=heads[stage], window, shift=(i % 2) * (window ÷ 2))
        }
    }
    memory = Rearrange(x, [N, y, z, E], [N, (y, z), E])
}

layer Decoder(@dtype(:int64) tokens: [N, T], memory: [N, L, E], words: [V, D]; layers: int, heads: int,
              hidden: int, positions: int) -> (y: [N, T, D]) {
    """
    The first layers of a multilingual BART: causal self-attention, attention over the page and a
    feed-forward network, each with a normalization before it.
    """
    # the first two rows of the table of positions are unused
    y = Gather(words, tokens) * sqrt(D) .+ Embedding(arange(T + 2, start=2); num=positions + 2, dim=D)
    y = LayerNorm(y)
    for i in 0:layers {
        y = y + MultiHeadAttention(LayerNorm(y); heads, causal=true)
        y = y + MultiHeadAttention(LayerNorm(y), memory; heads)
        y = y + MLP(LayerNorm(y); hidden)
    }
    y = LayerNorm(y)
}

model Donut(img: [N, 3, height, width], @dtype(:int64) ids: [N, T]; height: int = 2560, width: int = 1920,
            dim: int = 128, depths: (int...) = (2, 2, 14, 2), swin_heads: (int...) = (4, 8, 16, 32),
            window: int = 10, vocab: int = 57525, layers: int = 4, heads: int = 16, hidden: int = 4096,
            positions: int = 1536) -> (logits: [N, T, vocab]) {
    """
    Donut-base as in the training: `logits[:, t]` scores the token after `ids[:, t]`, which are the
    prompt of the task and the text to write.
    """
    param words: [vocab, 8 * dim]
    memory = SwinEncoder(img; dim, depths, heads=swin_heads, window)
    logits = Decoder(ids, memory, words; layers, heads, hidden, positions) * words'
}

model DonutRead(img: [N, 3, height, width], @dtype(:int64) prompt: [N, P]; height: int = 1280,
                width: int = 960, dim: int = 128, depths: (int...) = (2, 2, 14, 2),
                swin_heads: (int...) = (4, 8, 16, 32), window: int = 10, vocab: int = 57580,
                layers: int = 4, heads: int = 16, hidden: int = 4096, positions: int = 768, pad: int = 1,
                eos: int = 2, unknown: int = 3) -> (output: [N, positions]) {
    """
    Donut-base fine-tuned for receipts (CORD v2): writes the fields of the receipt behind the prompt
    <s_cord-v2>, always with the most probable token, until </s> or `positions` tokens.
    """
    param words: [vocab, 8 * dim]
    let decoder = Decoder(; layers, heads, hidden, positions)
    memory = SwinEncoder(img; dim, depths, heads=swin_heads, window)
    tokens = Concat(prompt, Expand(arange(pad + 1, start=pad), [N, positions - P]), axis=1)
    ended = full([N], false)
    step = arange(P + 1, start=P)
    while !All(ended), max=positions - P {
        # the causal decoder reads the whole text again instead of keeping its keys and values
        y = Gather(decoder(tokens, memory, words), step[0] - 1, axis=1)
        logits = Where(arange(vocab) .== unknown, -inf, y * words')
        token = Where(ended, pad, ArgMax(logits, axis=-1))
        # </s> is forced as the last token
        token = Where((step .== positions - 1) .& !ended, eos, token)
        tokens = Where(arange(positions) .== step, Unsqueeze(token, axis=1), tokens)
        ended = ended .| (token .== eos)
        step = step + 1
    }
    output = tokens
}
```

- **Fidelity:** faithful: `Donut` is the base model as in the training, at the full page size;
  `DonutRead` is the released model for receipts at 1280 x 960 pixels with the text generation of
  the official code. Left out: rotation, scaling and padding of the page, the tokenizer and the
  conversion to JSON.
- **Checked:** with the weights of the model for receipts against `VisionEncoderDecoderModel` of
  `transformers`. The scores of 41 tokens agree within 0.0002 (values up to 67), both at 1280 x 960
  and at 2560 x 1920 pixels; for 10 receipts of the test set `DonutRead` writes the same text token
  by token.
- **Generation:** the decoder reads the whole text again for every token instead of keeping keys and
  values. The unknown token is never written, and the end token is forced at the last place.
- **Parameters:** 201,852,024 for `Donut` as in the released base model, of which 58,905,600 are the
  word table; 201,121,912 for `DonutRead` with more words and fewer positions.
- **Std ops:** `Unsqueeze`, `Rearrange`, `Gather`, `const`, `MultiHeadAttention`, `Expand`,
  `Concat`, `LayerNorm`, `Where`, `arange`, `Reshape`, `MLP`, `PatchEmbed`, `Linear`, `sqrt`,
  `Embedding`, `full`, `All`, `ArgMax`.
- **Local layers:** `WindowAttention`, `Roll`, `SwinBlock`, `SwinEncoder` and `Decoder`.
- **ONNX:** exports with `sinnd-onnx`, 1,258 nodes for `Donut` and 1,306 for `DonutRead` (a `Loop`
  over the tokens).

## References

- **Paper:** Geewook Kim, Teakgyu Hong, Moonbin Yim, Jeongyeon Nam, Jinyoung Park, Jinyeong Yim,
  Wonseok Hwang, Sangdoo Yun, Dongyoon Han, Seunghyun Park, "OCR-free Document Understanding
  Transformer", ECCV 2022. <https://arxiv.org/abs/2111.15664>
- **Code:** <https://github.com/clovaai/donut>
- **Reference implementation:** `transformers` `VisionEncoderDecoderModel` with the weights at
  <https://huggingface.co/naver-clova-ix/donut-base> and
  <https://huggingface.co/naver-clova-ix/donut-base-finetuned-cord-v2>
- **Further reading:** Kenton Lee et al., "Pix2Struct: Screenshot Parsing as Pretraining for Visual
  Language Understanding", ICML 2023, <https://arxiv.org/abs/2210.03347>; Lukas Blecher et al.,
  "Nougat: Neural Optical Understanding for Academic Documents", 2023,
  <https://arxiv.org/abs/2308.13418>
