---
name: LLaVA
aliases: [Large Language and Vision Assistant]
authors: [Haotian Liu, Chunyuan Li, Qingyang Wu, Yong Jae Lee]
organization: [University of Wisconsin-Madison, Microsoft Research, Columbia University]
published: 2023-04-17
venue: NeurIPS 2023
field: multimodal
fields: [language]
tags: [transformer, vision-language, instruction-tuning, projector, clip, llama, chat, visual-question-answering, autoregressive]
parameters:
  LLaVA-1.5 7B: 7.06B
  LLaVA-1.5 13B: 13.4B
license: Apache-2.0 (code), Llama 2 Community License (weights of LLaVA-1.5)
sinnd: faithful
---

# LLaVA

LLaVA turns a chat model into one that can talk about images. A small network translates every patch
of the image into a vector like those of the words, and the language model reads them with the text.
It is trained on conversations about images that GPT-4 had written from captions. Its simple
construction, cheap to train, is the base of many later models.

## Purpose and applications

Language models that follow instructions were trained on examples of instructions. For images no
such data existed. LLaVA creates them: GPT-4, which here sees no image, gets the captions and the
boxes of the objects of an image and writes a conversation, a description or a question that needs
thinking.

The model answers questions, describes images, reads text in them and explains what is unusual.
LLaVA-1.5 was made as a simple baseline for research.

## Key innovations

- **Visual instruction tuning** (LLaVA, §3): 158,000 instructions about images from COCO, written by
  GPT-4 without seeing the images, teach the model to behave as an assistant.
- **Patches as tokens** (LLaVA, §4.1): one linear layer connects image encoder and language model,
  with no learned queries and no new layers in the language model.
- **Two short stages** (LLaVA, §4.2): first only the connection is trained on image descriptions,
  then connection and language model on the instructions.
- **LLaVA-1.5** (§3): two linear layers instead of one, larger images, and questions from public
  data sets with a sentence that asks for a short answer. This simple recipe beat models trained on
  far more data.

## Architecture

Reference variant: LLaVA-1.5 7B. `T` is the number of tokens of the text, 576 of which stand for the
image.

| Stage | Operation | Output shape |
|---|---|---|
| Image | padded to a square, 336 x 336 pixels | `[N, 3, 336, 336]` |
| Image encoder | CLIP ViT-L/14, 23 of its 24 blocks; the patches without the class token | `[N, 576, 1024]` |
| Connection | linear, GELU, linear | `[N, 576, 4096]` |
| Text | word vectors; the 576 tokens `<image>` are replaced by the patches | `[N, T, 4096]` |
| Language model | Vicuna-7B v1.5, 32 blocks with 32 heads | `[N, T, 4096]` |
| Scores | linear | `[N, T, 32064]` |

The **image encoder** stops before its last block. The authors found that these states keep more of
the details of an image: 90.92% against 89.96% on ScienceQA (LLaVA, Table 8).

The **language model** is [LLaMA](llama.md) 2, fine-tuned for conversations as Vicuna. Patches and
words pass the same causal attention, and the rotary positions count both.

A **conversation** has the form `USER: <image> question ASSISTANT: answer`, after a sentence that
introduces the assistant. The model continues it token by token.

The **first LLaVA** uses images of 224 x 224 pixels, so 256 patches, a single linear layer and the
first Vicuna.

## Features

- **Input:** one image of 336 x 336 pixels and a conversation of up to 4,096 tokens including the
  image.
- **Output:** text; a sentence such as "Answer the question using a single word or phrase." makes it
  short.
- **Languages:** trained on English instructions about images, but also answers in other languages
  that Vicuna knows.
- **Memory:** the 7B model runs in less than 8 GB with weights of 4 bits.
- **Checkpoints:** 7B and 13B, also as LoRA differences; code and training data are public.

## Compute and data

- **Training data, LLaVA:** 595,000 images with captions from CC3M, then 158,000 instructions:
  58,000 conversations, 23,000 descriptions and 77,000 questions that need reasoning.
- **Training data, LLaVA-1.5:** 558,000 images with captions, then 665,000 samples of instructions
  and questions.
- **Training cost, LLaVA-1.5:** on 8 A100 GPUs 5.5 and 20 hours for the two stages of the 13B model,
  3.5 and 10 hours for the 7B model.
- **Results, LLaVA:** 85.1% of the score of a GPT-4 that knows the captions, on questions about COCO
  images; 90.92% on ScienceQA, 92.53% when GPT-4 decides between both answers.
- **Results, LLaVA-1.5 (7B / 13B):** VQAv2 78.5 / 80.0%, GQA 62.0 / 63.3%, TextVQA 58.2 / 61.3%,
  MMBench 64.3 / 67.7%, MM-Vet 31.1 / 36.1.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| LLaVA-1.5 13B | 2023 | Vicuna-13B: 40 blocks, width 5,120, 40 heads | — |
| LLaVA-1.5-HD | 2023 | 448 x 448 pixels: parts of the image encoded one by one, and a small version of the whole; VQAv2 81.8% with 13B | — |
| LLaVA-NeXT (1.6) | 2024 | parts up to 672 x 672, 336 x 1344 or 1344 x 336 pixels, 760,000 instructions, language models up to 34B; that one reaches 51.1% on MMMU | — |
| LLaVA-OneVision | 2024 | SigLIP and Qwen2 with 0.5B, 7B or 72B; single images, several images and videos | — |
| InternVL | 2023 | trains an image encoder of 6B parameters to fit language models; its chat models connect it by a small network or by a changed LLaMA with learned queries | — |
| PaliGemma | 2024 | SigLIP, one linear layer and Gemma 2B; image and question see each other fully, made for fine-tuning | — |
| BLIP-2 | 2023 | 32 learned queries instead of all patches, frozen language model | [BLIP-2](blip-2.md) |
| Qwen-VL | 2023 | own image encoder, boxes, in later versions images of any size and videos | [Qwen-VL](qwen-vl.md) |

## Lineage

- **Predecessors:** [CLIP](clip.md) (image encoder), [LLaMA](llama.md) and Vicuna (language model),
  [Flamingo](flamingo.md) and [BLIP-2](blip-2.md) (images for language models), Alpaca (instructions
  written by a language model).
- **Successors:** LLaVA-NeXT, LLaVA-OneVision; PaliGemma also connects its parts by a single linear
  layer. [OpenVLA](openvla.md) controls robots with the same construction.

## Strengths and weaknesses

### Strengths

- Simple: finished image encoder and language model and two linear layers.
- Trained in about a day on 8 GPUs with public data only.
- Keeps all patches, so details are not lost in a summary.
- Good conversations, since the language model is trained with the images.

### Weaknesses

- Every image costs 576 tokens, much more than the 32 of BLIP-2; larger images make it worse.
- 336 x 336 pixels are too few for small print and documents.
- Trained on single images, so several images or videos are not supported well.
- Invents objects that are not in the image.
- The instructions come from GPT-4, whose terms of use restrict the data and models trained with
  them.

## SiNND

```sinnd
import std.nn

layer VisionBlock(x: [N, L, D]; heads: int) -> (y: [N, L, D]) {
    """Block of CLIP: attention and a feed-forward network with quick GELU, normalized before."""
    x = x + MultiHeadAttention(LayerNorm(x); heads)
    y = x + Linear(QuickGELU(Linear(LayerNorm(x), out=4D)), out=D)
}

layer VisionEncoder(img: [N, 3, H, W]; patch: int, width: int, layers: int, heads: int)
    -> (y: [N, (H / patch) * (W / patch), width]) {
    """
    The vision transformer of CLIP without its last block: the states of the patches before it
    keep more of the details of the image. `layers` counts the blocks that run.
    """
    param class_token: [1, width]
    param positions: [(H / patch) * (W / patch) + 1, width]
    x = Conv(img, out=width, kernel=patch, stride=patch, use_bias=false)
    x = Rearrange(x, [N, width, h, w], [N, (h, w), width])
    x = LayerNorm(Concat(Expand(class_token, [N, 1, width]), x, axis=1) .+ positions)
    for i in 0:layers {
        x = VisionBlock(x; heads)
    }
    y = x[:, 1:end]
}

layer Projector(x: [N, S, C]; dim: int) -> (y: [N, S, dim]) {
    """Two linear layers turn the features of every patch into a vector like those of the words."""
    y = Linear(GELU(Linear(x, out=dim)), out=dim)
}

layer Insert(@dtype(:int64) ids: [N, T], words: [V, D], visual: [N, S, D]; image: int) -> (y: [N, T, D]) {
    """Word vectors, in which the `S` tokens <image> of every text are replaced by the patches in order."""
    here = ids .== image
    number = max(CumSum(Where(here, 1, 0), axis=1) - 1, 0)
    # a text without an image must not read beyond the patches
    row = min(number, S - 1) .+ Unsqueeze(arange(N) * S, axis=1)
    y = Where(Unsqueeze(here, axis=2), Gather(Rearrange(visual, [N, S, D], [(N, S), D]), row), Gather(words, ids))
}

layer Attention(x: [N, T, D], c: [N, T, R], s: [N, T, R]; heads: int) -> (y: [N, T, D]) {
    """Causal self-attention of LLaMA with rotary positions."""
    q = RotaryEmbedding(Linear(x, out=D, use_bias=false), c, s; heads)
    k = RotaryEmbedding(Linear(x, out=D, use_bias=false), c, s; heads)
    v = Linear(x, out=D, use_bias=false)
    y = Linear(ScaledDotProductAttention(q, k, v; heads, causal=true), out=D, use_bias=false)
}

layer Decoder(x: [N, T, D]; layers: int, heads: int, hidden: int) -> (y: [N, T, D]) {
    """Vicuna: the blocks of LLaMA and the final normalization. Patches and words count as positions alike."""
    (c, s) = RotaryCache(Expand(arange(T, step=1.0), [N, T]); dim=D / heads)
    for i in 0:layers {
        x = x + Attention(RMSNorm(x), c, s; heads)
        x = x + GatedMLP(RMSNorm(x); hidden)
    }
    y = RMSNorm(x)
}

model LLaVA(img: [N, 3, resolution, resolution], @dtype(:int64) ids: [N, T]; resolution: int = 336,
            patch: int = 14, width: int = 1024, vision_layers: int = 23, vision_heads: int = 16,
            vocab: int = 32064, dim: int = 4096, layers: int = 32, heads: int = 32, hidden: int = 11008,
            image: int = 32000) -> (logits: [N, T, vocab]) {
    """
    LLaVA-1.5 7B. `ids` holds 576 tokens <image> at the place of the image; `logits[:, t]` scores
    the token after `ids[:, t]`.
    """
    param words: [vocab, dim]
    visual = Projector(VisionEncoder(img; patch, width, layers=vision_layers, heads=vision_heads); dim)
    y = Decoder(Insert(ids, words, visual; image); layers, heads, hidden)
    logits = Linear(y, out=vocab, use_bias=false)
}

model LLaVAGenerate(img: [N, 3, resolution, resolution], @dtype(:int64) prompt: [N, P]; resolution: int = 336,
                    patch: int = 14, width: int = 1024, vision_layers: int = 23, vision_heads: int = 16,
                    vocab: int = 32064, dim: int = 4096, layers: int = 32, heads: int = 32,
                    hidden: int = 11008, image: int = 32000, max_new: int = 128, eos: int = 2)
    -> (output: [N, P + max_new]) {
    """
    Answers the last request of the conversation `prompt` with the most probable tokens until </s>
    or by `max_new` tokens.
    """
    param words: [vocab, dim]
    let decoder = Decoder(; layers, heads, hidden)
    let head = Linear(; out=vocab, use_bias=false)
    visual = Projector(VisionEncoder(img; patch, width, layers=vision_layers, heads=vision_heads); dim)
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
```

- **Fidelity:** faithful to LLaVA-1.5 7B; 13B has `dim=5120, layers=40, heads=40, hidden=13824`.
  `ids` holds the token `<image>` 576 times, as the processor of `transformers` writes it; the
  official code inserts the patches at one mark, with the same result. Left out: padding and scaling
  of the image and the tokenizer.
- **Checked:** with the released weights against `LlavaForConditionalGeneration` of `transformers`.
  For a conversation of 630 tokens the most probable token is the same everywhere and the scores
  agree within 0.012 (values up to 25.7), the rounding of 32-bit numbers over 32 blocks. Asked for
  one sentence about a photo, both write "Two cats sleeping on a pink blanket." With a small random
  configuration and two texts that have their images at different places, scores agree within 1e-5
  and generated tokens are equal.
- **Unused weights:** the released file also has the last block and the last normalization of CLIP,
  12,598,272 parameters that no output needs.
- **Generation:** `LLaVAGenerate` reads the whole conversation again for every token instead of
  keeping keys and values.
- **Parameters:** 7,050,828,800: image encoder 290,909,184, connection 20,979,712, language model
  6,738,939,904. With the unused ones it is the 7,063,427,072 of the released file.
- **Std ops:** `MultiHeadAttention`, `LayerNorm`, `Linear`, `QuickGELU`, `Conv`, `Rearrange`,
  `Concat`, `Expand`, `GELU`, `max`, `CumSum`, `Where`, `min`, `Unsqueeze`, `arange`, `Gather`,
  `RotaryEmbedding`, `ScaledDotProductAttention`, `RotaryCache`, `RMSNorm`, `GatedMLP`, `full`,
  `All`, `ArgMax`.
- **Local layers:** `VisionBlock`, `VisionEncoder`, `Projector`, `Insert`, `Attention` and
  `Decoder`.
- **ONNX:** exports with `sinnd-onnx`, 1,070 nodes for `LLaVA` and 1,111 for `LLaVAGenerate` (a
  `Loop` over the tokens). The weights are above 2 GB, so they need `--external-data` or
  `--weights inputs`.

## References

- **Paper:** Haotian Liu, Chunyuan Li, Qingyang Wu, Yong Jae Lee, "Visual Instruction Tuning",
  NeurIPS 2023. <https://arxiv.org/abs/2304.08485>
- **Paper (LLaVA-1.5):** Haotian Liu, Chunyuan Li, Yuheng Li, Yong Jae Lee, "Improved Baselines with
  Visual Instruction Tuning", CVPR 2024. <https://arxiv.org/abs/2310.03744>
- **Code:** <https://github.com/haotian-liu/LLaVA>
- **Reference implementation:** `transformers` `LlavaForConditionalGeneration` with the weights at
  <https://huggingface.co/llava-hf/llava-1.5-7b-hf>; the original ones at
  <https://huggingface.co/liuhaotian/llava-v1.5-7b>
- **Further reading:** Haotian Liu et al., "LLaVA-NeXT: Improved reasoning, OCR, and world
  knowledge", 2024, <https://llava-vl.github.io/blog/2024-01-30-llava-next/>; Bo Li et al.,
  "LLaVA-OneVision: Easy Visual Task Transfer", 2024, <https://arxiv.org/abs/2408.03326>; Zhe Chen
  et al., "InternVL: Scaling up Vision Foundation Models and Aligning for Generic Visual-Linguistic
  Tasks", CVPR 2024, <https://arxiv.org/abs/2312.14238>; Lucas Beyer et al., "PaliGemma: A versatile
  3B VLM for transfer", 2024, <https://arxiv.org/abs/2407.07726>
