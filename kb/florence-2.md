---
name: Florence-2
authors: [Bin Xiao, Haiping Wu, Weijian Xu, Xiyang Dai, Houdong Hu, et al.]
organization: [Microsoft]
published: 2023-11-10
venue: CVPR 2024
field: multimodal
fields: [vision/detection, vision/segmentation]
tags: [transformer, encoder-decoder, davit, window-attention, channel-attention, vision-language, multitask, location-tokens, image-captioning, detection, ocr]
parameters:
  Florence-2-base: 232M
  Florence-2-large: 777M
license: MIT
sinnd: faithful
---

# Florence-2

Florence-2 solves many vision tasks with one small model that writes text. A sentence names the
task, and the answer is a caption, or boxes and outlines whose coordinates are words of the
vocabulary. It was trained on 5 billion annotations for 126 million images, most of them made by
other models.

## Purpose and applications

Captions, object detection, text recognition and segmentation usually need models with different
outputs and losses. Florence-2 treats all of them as translation from an image and a request to a
text, so one model and one loss suffice.

It describes images in three levels of detail, finds objects, finds what a phrase refers to,
outlines regions and reads text with its place. With 232 or 777 million parameters it runs on small
hardware, and it is often fine-tuned for a single task.

## Key innovations

- **One interface for all tasks** (§2, §3): a request in words selects the task; detection and
  segmentation need no layers of their own.
- **FLD-5B** (§4): 126 million images with 500 million texts, 1.3 billion pairs of region and text
  and 3.6 billion links between phrases and regions. Specialized models annotate, filters clean, and
  the model trained on the result improves the annotations again.

## Architecture

Reference variant: Florence-2-large as published in June 2024. `P` is the number of tokens of the
request, `L` that of the answer.

| Stage | Operation | Output shape |
|---|---|---|
| Image | scaled to 768 x 768 pixels, without keeping the proportions | `[N, 3, 768, 768]` |
| Image encoder | DaViT: four stages with 1, 1, 9 and 1 pairs of blocks, widths 256, 512, 1,024 and 2,048 | `[N, 2048, 24, 24]` |
| Image tokens | positions added; the mean of all places and the 576 places; linear, layer normalization | `[N, 577, 1024]` |
| Encoder | image tokens and request, 12 layers with 16 heads | `[N, 577 + P, 1024]` |
| Decoder | 12 layers with 16 heads | `[N, L, 1024]` |
| Scores | the word vectors again | `[N, L, 51289]` |

**DaViT** alternates two kinds of attention. The first works inside windows of 12 x 12 places. In
the second, the channels take the role of the tokens: within a group of 32 channels each is compared
with the others over the whole image. Before attention and feed-forward network, a 3 x 3 convolution
per channel adds the positions.

The **language model** is [BART](bart.md) with a larger vocabulary. New tokens stand for 1,000 steps
across the width or the height. A box is four such tokens, a quadrangle around text eight, an
outline any number.

**Requests** are fixed sentences. The name `<OD>` stands for "Locate the objects with category name
in the image.", and the answer reads `cat<loc_10><loc_113><loc_496><loc_988>`.

The **answer** is found by a beam search with 3 hypotheses that never repeats three tokens in a row.

## Features

- **Tasks:** captions in three lengths, object detection, regions with descriptions, region
  proposals, phrases to boxes, phrase or region to outline, open-vocabulary detection, region to
  category or description, text recognition with and without place.
- **Input:** one image and a request; the length of request and answer is limited to 1,024 tokens,
  in the published large model to 4,096.
- **Output:** text; boxes and outlines are read from the location tokens.
- **Checkpoints:** base and large, and both fine-tuned on a mix of public data sets (`-ft`), in
  16-bit numbers.

## Compute and data

- **Training data:** FLD-5B, with images from ImageNet-22k, Objects365, Open Images, Conceptual
  Captions and LAION.
- **Training:** the image encoder starts from UniCL, the language model from BART. 3 billion samples
  with 384 x 384 pixels, then 0.5 billion (base) or 0.1 billion (large) with 768 x 768. The
  published large model saw another 0.1 billion with the longer context.
- **Results without fine-tuning (base / large):** COCO captions 133.0 / 135.6 CIDEr, NoCaps 118.7 /
  120.8, COCO detection 34.7 / 37.5% AP, RefCOCO 53.9 / 56.3%.
- **Results fine-tuned on public data (base / large):** COCO captions 140.0 / 143.3 CIDEr, VQAv2
  79.7 / 81.7%, TextVQA 63.6 / 73.5%, COCO detection 41.4 / 43.4% AP, RefCOCO 92.6 / 93.4%.
- **As a backbone:** the DaViT-B of the base model gives 59.2% AP on COCO with the detector DINO.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Florence-2-base | 2023 | widths 128 to 1,024, language model with 6 + 6 layers, width 768, 12 heads | — |
| Florence-2-large-ft, -base-ft | 2024 | fine-tuned on public data for captions, detection, questions and others | — |
| Florence | 2021 | first model of the name: an image and a text encoder trained by contrast, with adapters per task | — |
| Pix2Seq | 2021 | object detection as text, boxes as coordinate tokens | — |
| Kosmos-2 | 2023 | location tokens in a decoder-only language model | — |
| Donut | 2021 | the same construction for pages: image encoder and BART decoder | [Donut](donut.md) |

## Lineage

- **Predecessors:** DaViT (image encoder), [BART](bart.md) (language model),
  [Swin Transformer](swin-transformer.md) (attention in windows), Pix2Seq (coordinates as tokens),
  [Grounding DINO](grounding-dino.md) and [Segment Anything](segment-anything.md) (annotations of
  the training data).
- **Successors:** none that keeps the construction; larger models such as [Qwen-VL](qwen-vl.md) also
  write boxes as text.

## Strengths and weaknesses

### Strengths

- One model of moderate size for many tasks, all reached by words.
- No anchors, matching or output layers per task.
- Easy to fine-tune: a new task is a new kind of text.
- Public weights under a free license.

### Weaknesses

- Detection stays behind special detectors, 37.5 to 43.4% AP on COCO.
- Boxes have no scores, and scenes with many objects need long, slow answers.
- Images are squeezed into a square of 768 pixels, and places are known to a thousandth of the side
  only.
- Not a chat model: it knows the trained requests and little of the world.

## SiNND

```sinnd
import std.nn

# --- image encoder ---

layer WindowAttention(x: [N, H, W, C]; heads: int, window: int) -> (y: [N, H, W, C]) {
    """Self-attention inside each window of `window` x `window` places."""
    let a = window
    let b = window
    x = Rearrange(x, [N, (rows, a), (columns, b), C], [(N, rows, columns), (a, b), C])
    y = Rearrange(MultiHeadAttention(x; heads), [(N, rows, columns), (a, b), C], [N, (rows, a), (columns, b), C])
}

layer ChannelAttention(x: [N, H, W, C]; groups: int) -> (y: [N, H, W, C]) {
    """
    Attention between channels instead of places: inside each of `groups` groups, every channel
    is a token whose vector is its whole map, so all places of the image take part.
    """
    q = Rearrange(Linear(x, out=C), [N, H, W, (groups, c)], [(N, groups), c, (H, W)])
    k = Rearrange(Linear(x, out=C), [N, H, W, (groups, c)], [(N, groups), c, (H, W)])
    v = Rearrange(Linear(x, out=C), [N, H, W, (groups, c)], [(N, groups), c, (H, W)])
    h = ScaledDotProductAttention(q, k, v)
    y = Linear(Rearrange(h, [(N, groups), c, (H, W)], [N, H, W, (groups, c)]), out=C)
}

layer VisionBlock(x: [N, C, H, W]; heads: int, window: int, channels: bool) -> (y: [N, C, H, W]) {
    """Block of DaViT: attention in windows or between channels, and a feed-forward network, each after a convolution per channel."""
    x = x + Conv(x, out=C, kernel=3, pad=:same, groups=C)
    h = LayerNorm(Rearrange(x, [N, C, H, W], [N, H, W, C]))
    if channels {
        h = ChannelAttention(h, groups=heads)
    } else {
        h = WindowAttention(h; heads, window)
    }
    x = x + Rearrange(h, [N, H, W, C], [N, C, H, W])
    x = x + Conv(x, out=C, kernel=3, pad=:same, groups=C)
    h = MLP(LayerNorm(Rearrange(x, [N, C, H, W], [N, H, W, C])))
    y = x + Rearrange(h, [N, H, W, C], [N, C, H, W])
}

layer VisionEncoder(img: [N, 3, H, W]; widths: (int...), depths: (int...), heads: (int...), window: int,
                    positions: int, dim: int) -> (y: [N, (H / 2^(len(widths) + 1)) * (W / 2^(len(widths) + 1)) + 1, dim]) {
    """
    DaViT: four stages, each begun by a convolution that lowers the resolution. The result is the
    mean of all places, followed by the places themselves, with learned positions.
    """
    x = LayerNorm(Conv(img, out=widths[0], kernel=7, stride=4, pad=3), axis=1)
    for (stage, width) in enumerate(widths) {
        if stage > 0 {
            x = Conv(LayerNorm(x, axis=1), out=width, kernel=3, stride=2, pad=1)
        }
        for i in 0:depths[stage] {
            x = VisionBlock(x, heads=heads[stage]; window, channels=false)
            x = VisionBlock(x, heads=heads[stage]; window, channels=true)
        }
    }
    let C = widths[-1]
    x = Rearrange(x, [N, C, h, w], [N, h, w, C])
    param rows: [positions, C / 2]
    param columns: [positions, C / 2]
    place = Concat(Expand(Unsqueeze(columns[0:w], axis=0), [h, w, C / 2]),
                   Expand(Unsqueeze(rows[0:h], axis=1), [h, w, C / 2]), axis=2)
    # the encoder also numbers the frames of a video; an image is frame 0
    x = x .+ place .+ SinusoidalPositions(zeros([1]), dim=C)
    x = Rearrange(x, [N, h, w, C], [N, (h, w), C])
    x = Concat(Mean(x, axes=(1,), keepdims=true), x, axis=1)
    y = LayerNorm(Linear(x, out=dim, use_bias=false))
}

# --- language model ---

layer AddPositions(x: [N, L, D]; positions: int) -> (y: [N, L, D]) {
    """Adds learned vectors of the positions (the first two rows are unused) and normalizes."""
    y = LayerNorm(x .+ Embedding(arange(L + 2, start=2); num=positions + 2, dim=D))
}

layer Encoder(image: [N, S, D], @dtype(:int64) prompt: [N, P], @dtype(:int64) mask: [N, P], words: [V, D];
              layers: int, heads: int, hidden: int, positions: int)
    -> (memory: [N, S + P, D], bias: [N, 1, 1, S + P]) {
    """The encoder of BART reads the image and the task; words with `mask` 0 are padding."""
    let T = S + P
    seen = Concat(full([N, S], true), mask .!= 0, axis=1)
    bias = Where(Rearrange(seen, [N, T], [N, 1, 1, T]), 0.0, -inf)
    x = AddPositions(Concat(image, Gather(words, prompt), axis=1); positions)
    for i in 0:layers {
        x = LayerNorm(x + MultiHeadAttention(x; mask=Expand(bias, [N, 1, T, T]), heads))
        x = LayerNorm(x + MLP(x; hidden))
    }
    memory = x
}

layer Decoder(@dtype(:int64) tokens: [N, L], memory: [N, T, D], bias: [N, 1, 1, T], words: [V, D];
              layers: int, heads: int, hidden: int, positions: int) -> (y: [N, L, D]) {
    """The decoder of BART writes the answer from left to right."""
    y = AddPositions(Gather(words, tokens); positions)
    for i in 0:layers {
        y = LayerNorm(y + MultiHeadAttention(y; heads, causal=true))
        y = LayerNorm(y + MultiHeadAttention(y, memory, Expand(bias, [N, 1, L, T]); heads))
        y = LayerNorm(y + MLP(y; hidden))
    }
}

# --- models ---

model Florence2(img: [N, 3, size, size], @dtype(:int64) prompt: [N, P], @dtype(:int64) mask: [N, P],
                @dtype(:int64) target: [N, L]; size: int = 768, widths: (int...) = (256, 512, 1024, 2048),
                depths: (int...) = (1, 1, 9, 1), vision_heads: (int...) = (8, 16, 32, 64), window: int = 12,
                places: int = 50, vocab: int = 51289, dim: int = 1024, layers: int = 12, heads: int = 16,
                hidden: int = 4096, positions: int = 4096) -> (logits: [N, L, vocab]) {
    """
    Florence-2-large: `prompt` is the task in words, `target` is </s> followed by the answer, and
    `logits[:, t]` scores the token after `target[:, t]`. The last 1,024 tokens or so of the
    vocabulary are special ones, among them 1,000 for places in the image.
    """
    param words: [vocab, dim]
    image = VisionEncoder(img; widths, depths, heads=vision_heads, window, positions=places, dim)
    (memory, bias) = Encoder(image, prompt, mask, words; layers, heads, hidden, positions)
    logits = Decoder(target, memory, bias, words; layers, heads, hidden, positions) * words'
}

model Florence2Generate(img: [N, 3, size, size], @dtype(:int64) prompt: [N, P], @dtype(:int64) mask: [N, P];
                        size: int = 768, widths: (int...) = (256, 512, 1024, 2048),
                        depths: (int...) = (1, 1, 9, 1), vision_heads: (int...) = (8, 16, 32, 64),
                        window: int = 12, places: int = 50, vocab: int = 51289, dim: int = 1024,
                        layers: int = 12, heads: int = 16, hidden: int = 4096, positions: int = 4096,
                        beam: int = 3, max_len: int = 1024, bos: int = 0, pad: int = 1, eos: int = 2)
    -> (answer: [N, max_len], score: [N]) {
    """
    Beam search with the settings of the released model: answers start with <s>, end with </s> and
    contain no three tokens in a row twice. Of the `2beam` best continuations, those among the
    first `beam` that end are finished answers and the best `beam` others go on, until `beam`
    answers are finished. `score` is the mean log probability of the tokens.
    """
    param words: [vocab, dim]
    let decoder = Decoder(; layers, heads, hidden, positions)
    image = VisionEncoder(img; widths, depths, heads=vision_heads, window, positions=places, dim)
    (memory, bias) = Encoder(image, prompt, mask, words; layers, heads, hidden, positions)
    sentence = FloorDiv(arange(N * beam), beam)
    memory = Gather(memory, sentence)
    bias = Gather(bias, sentence)
    tokens = Expand(arange(eos + 1, start=eos), [N * beam, max_len + 1])  # </s>, then the answer
    answer = Expand(arange(pad + 1, start=pad), [N, max_len])
    score = full([N], -inf)
    finished = Expand(arange(1), [N])                                   # answers per image
    # the hypotheses are equal at the start: only one of them may be extended
    scores = Expand(Where(Unsqueeze(arange(beam), axis=0) .== 0, 0.0, -inf), [N, beam])
    word_ids = arange(vocab)
    step = arange(1)
    length = ones([1])
    while Any(finished .< beam), max=max_len {
        # the causal decoder reads the whole prefix again instead of keeping its keys and values
        y = Gather(decoder(tokens, memory, bias, words), step[0]; axis=1)
        log_probs = LogSoftmax(y * words')
        # a word is barred if the last two words and it are a trigram of the prefix
        last = Gather(tokens, step[0]; axis=1)
        before = Gather(tokens, max(step - 1, 0)[0]; axis=1)
        seen = (tokens[:, 0:max_len - 1] .== Unsqueeze(before, axis=1)) .& (tokens[:, 1:max_len] .== Unsqueeze(last, axis=1)) .& (arange(max_len - 1) .+ 2 .<= step)
        repeats = Any(Unsqueeze(Where(seen, tokens[:, 2:max_len + 1], -1), axis=2) .== word_ids; axes=(1,))
        # the first and the last possible token are given, so they count as certain
        forced = (step .== 0) .| (step .== max_len - 1)
        given = Where(word_ids .== Where(step .== 0, bos, eos), 0.0, -inf)
        log_probs = Where(forced, given, Where(repeats, -inf, log_probs))
        total = Unsqueeze(scores, axis=2) .+ Rearrange(log_probs, [(N, beam), V], [N, beam, V])
        (best, index) = TopK(Rearrange(total, [N, B, V], [N, (B, V)]); k=2beam)
        row = FloorDiv(index, vocab) .+ Unsqueeze(arange(N) * beam, axis=1)
        word = Mod(index, vocab)
        ends = (word .== eos) .& (best .> -inf)
        # finished answers: at most `beam` per image
        among = ends .& (arange(2beam) .< beam)
        counted = CumSum(Where(among, 1, 0); axis=1) .+ Unsqueeze(finished, axis=1)
        taken = among .& (counted .<= beam)
        (top, at) = TopK(Where(taken, best ./ length, -inf); k=1)
        prefix = Gather(tokens, GatherElements(row, at; axis=1)[:, 0])[:, 1:end]
        better = top .> Unsqueeze(score, axis=1)
        ended = Where(arange(max_len) .< step, prefix, Where(arange(max_len) .== step, eos, pad))
        answer = Where(better, ended, answer)
        score = max(score, top[:, 0])
        finished = min(counted[:, -1], beam)
        # the best continuations that go on
        (_, open) = TopK(arange(2beam) .+ Where(ends, 2beam, 0); k=beam, largest=false)
        scores = GatherElements(best, open; axis=1)
        tokens = Gather(tokens, Reshape(GatherElements(row, open; axis=1), [N * beam]))
        step = step + 1
        length = length + 1
        tokens = Where(Unsqueeze(arange(max_len + 1), axis=0) .== step,
                       Reshape(GatherElements(word, open; axis=1), [N * beam, 1]), tokens)
    }
}
```

- **Fidelity:** faithful to the released Florence-2-large with its beam search. Left out: scaling of
  the image, tokenizer and the conversion of the answer to boxes. The side of the image must be a
  multiple of 384, since maps are not filled up to whole windows; the official code always uses 768.
- **Checked:** with the released weights against `Florence2ForConditionalGeneration` of
  `transformers`. For two photos with requests of different length, the scores agree within 4e-5
  (values up to 29). Captions and detected objects with their boxes are equal token by token, their
  scores agree in six digits. One photo gives "Two cats laying on a pink couch with remotes."
- **Generation:** `Florence2Generate` reads the whole answer again for every token instead of
  keeping keys and values.
- **Frame number:** the released encoder adds a vector for the number of the frame. An image is
  frame 0, whose vector is 0, 1, 0, 1, ...
- **Parameters:** 776,465,408. The released file also holds the table of the frame numbers (204,800)
  and an offset of the scores (51,289), which is zero. The paper gives 771M, the released base model
  has 232M.
- **Std ops:** `Rearrange`, `MultiHeadAttention`, `Linear`, `ScaledDotProductAttention`, `Conv`,
  `LayerNorm`, `MLP`, `Concat`, `Expand`, `Unsqueeze`, `SinusoidalPositions`, `zeros`, `Mean`,
  `Embedding`, `arange`, `full`, `Where`, `Gather`, `FloorDiv`, `ones`, `Any`, `LogSoftmax`, `max`,
  `TopK`, `Mod`, `CumSum`, `GatherElements`, `min`, `Reshape`.
- **Local layers:** `WindowAttention`, `ChannelAttention`, `VisionBlock`, `VisionEncoder`,
  `AddPositions`, `Encoder` and `Decoder`.
- **ONNX:** exports with `sinnd-onnx`, 1,568 nodes for `Florence2` and 1,233 for `Florence2Generate`
  (a `Loop` over the tokens). The weights are above 2 GB, so they need `--external-data` or
  `--weights inputs`.

## References

- **Paper:** Bin Xiao, Haiping Wu, Weijian Xu, Xiyang Dai, Houdong Hu, Yumao Lu, Michael Zeng, Ce
  Liu, Lu Yuan, "Florence-2: Advancing a Unified Representation for a Variety of Vision Tasks", CVPR
  2024. <https://arxiv.org/abs/2311.06242>
- **Code and weights:** <https://huggingface.co/microsoft/Florence-2-large>
- **Reference implementation:** `transformers` `Florence2ForConditionalGeneration` with the weights
  at <https://huggingface.co/florence-community/Florence-2-large>
- **Further reading:** Mingyu Ding et al., "DaViT: Dual Attention Vision Transformers", ECCV 2022,
  <https://arxiv.org/abs/2204.03645>; Ting Chen et al., "Pix2seq: A Language Modeling Framework for
  Object Detection", ICLR 2022, <https://arxiv.org/abs/2109.10852>; Zhiliang Peng et al., "Kosmos-2:
  Grounding Multimodal Large Language Models to the World", 2023, <https://arxiv.org/abs/2306.14824>
