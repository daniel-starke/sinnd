---
name: Flamingo
aliases: [OpenFlamingo]
authors: [Jean-Baptiste Alayrac, Jeff Donahue, Pauline Luc, Antoine Miech, Iain Barr, et al.]
organization: [DeepMind]
published: 2022-04-29
venue: NeurIPS 2022
field: multimodal
fields: [language]
tags: [transformer, vision-language, cross-attention, perceiver-resampler, few-shot, in-context-learning, frozen-backbone, autoregressive, alibi]
parameters:
  Flamingo-3B: 3.2B
  Flamingo-9B: 9.3B
  Flamingo-80B: 80B
  OpenFlamingo-3B: 2.56B
license: MIT (OpenFlamingo); Flamingo itself is not released
sinnd: faithful
---

# Flamingo

Flamingo gives eyes to a finished language model. The model itself stays frozen; new layers between
its blocks let the text look at images and videos. Shown a few examples in the prompt, it solves new
tasks such as describing images or answering questions about them without any further training.
OpenFlamingo is the open copy.

## Purpose and applications

[GPT-3](gpt.md) learns a new task from a few examples in its prompt, but only with text. Models for
images either compared an image with given sentences, as [CLIP](clip.md) does, or had to be trained
for every task on thousands of examples. Flamingo takes a prompt in which images, videos and text
alternate, and continues it with text.

It describes images and videos, answers questions and holds conversations about them. Flamingo
stayed inside DeepMind; OpenFlamingo and IDEFICS rebuilt it with public data and models. The gated
cross-attention became one of the two usual ways to connect images with a language model, beside
inserting them as tokens like [LLaVA](llava.md).

## Key innovations

- **Gated cross-attention between frozen blocks** (§2.2): new layers read the image and pass a gate
  `tanh(a)` with `a = 0` at the start, so the training begins with the unchanged language model.
  Without the gates the overall score falls by 4.2%.
- **Perceiver resampler** (§2.1): 64 learned vectors read all features of an image or video and
  stand for it, whatever its size.
- **One image at a time** (§2.3): every token looks only at the last image before it and learns of
  earlier ones through the text. Trained with at most 5 images per sequence, the model makes use of
  32 in a prompt.
- **Web pages as training data** (§2.4): 43 million pages with images at their places in the text
  teach the model to continue mixed prompts. Without them the overall score falls by 17%.

## Architecture

Reference variant: OpenFlamingo-3B. `M` is the number of images, `T` the number of tokens.

| Stage | Operation | Output shape |
|---|---|---|
| Images | 224 x 224 pixels | `[N, M, 3, 224, 224]` |
| Vision encoder | CLIP ViT-L/14, frozen, 24 blocks; the 256 patches without the class token | `[N * M, 256, 1024]` |
| Resampler | 6 layers, 8 heads: 64 vectors read the patches and themselves | `[N, 64 * M, 1024]` |
| Text | word vectors; `<image>` marks the place of an image | `[N, T, 2048]` |
| 24 times | gated cross-attention with 8 heads and feed-forward network, then a frozen block of MPT-1B | `[N, T, 2048]` |
| Scores | normalization, product with the word table | `[N, T, 50280]` |

The **resampler** joins its own vectors to the features of the image as keys and values. In Flamingo
learned vectors for the time are added to the frames of a video first; OpenFlamingo has no videos.

The **new layers** consist of an attention and a feed-forward network, each with a gate. A mask lets
a token see only the 64 vectors of the last image before it. Text before the first image reads
nothing.

The **language model** MPT-1B normalizes queries and keys, has no biases, and uses [ALiBi](bloom.md)
instead of learned positions. Flamingo is built on Chinchilla models with 1.4B, 7B and 70B
parameters and on an NFNet-F6 for the images, which it pre-trained like CLIP.

At **use** the prompt repeats the pattern `<image>` text `<|endofchunk|>` for the examples and ends
with the image and the start of the text in question. The papers continue it with a beam search of
width 3 until the next end of a chunk.

## Features

- **Input:** text with any number of images in between; Flamingo also takes videos, at one frame per
  second in the training.
- **Few-shot:** 4 to 32 examples in the prompt replace a training.
- **Frozen parts:** vision encoder and language model stay as they are except for the word vectors;
  OpenFlamingo-3B trains 1.05B parameters.
- **Cost of an image:** 64 vectors in the cross-attention, no additional tokens in the text.
- **Checkpoints:** five versions of OpenFlamingo with 3B, 4B and 9B parameters; the files hold only
  the trained parts.

## Compute and data

- **Training data:** Flamingo: 43 million web pages (M3W), 1.8 billion images with alternative texts
  (ALIGN), 312 million with longer descriptions (LTIP) and 27 million videos (VTP). OpenFlamingo: 60
  million sequences of Multimodal C4 and 120 million images of LAION-2B.
- **Training cost:** Flamingo-80B: 1,536 TPUv4 chips for 15 days. OpenFlamingo: 64 A100 GPUs.
- **Results, Flamingo-80B:** with 32 examples 113.8 CIDEr on COCO captions and 67.6% on VQAv2. Best
  few-shot results on 16 tasks, and better than the best fine-tuned models on 6 of them; fine-tuned
  itself, 82.0% on VQAv2.
- **Results, 3B with 0 / 4 / 32 examples:** COCO captions 73.0 / 85.0 / 99.0 CIDEr for Flamingo and
  74.9 / 77.3 / 93.0 for OpenFlamingo; VQAv2 49.2 / 53.2 / 57.1% and 44.6 / 45.8 / 47.0%.
- **Overall:** OpenFlamingo-3B reaches 85% and the 9B model 89% of the results of the Flamingo of
  the same size, on average over seven tasks.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Flamingo-9B, 80B | 2022 | new layers only before every 4th or 7th block; resampler of width 1,536 with 16 heads in all sizes | — |
| OpenFlamingo-4B | 2023 | RedPajama-3B as the language model, new layers in every 2nd block; the vectors of the two special tokens stay random | — |
| OpenFlamingo-9B | 2023 | MPT-7B, new layers in every 4th block | — |
| IDEFICS | 2023 | 9B and 80B on LLaMA, trained on OBELICS, 141 million open web pages; also normalizes queries and keys | — |
| Llama 3.2 Vision | 2024 | cross-attention after every 4th block of a frozen Llama 3; it reads all patches of a ViT-H/14, no resampler | [LLaMA](llama.md) |
| BLIP-2 | 2023 | hands 32 vectors to the language model as tokens, no new layers in it | [BLIP-2](blip-2.md) |
| LLaVA | 2023 | every patch becomes a token, the language model is trained too | [LLaVA](llava.md) |

## Lineage

- **Predecessors:** [Perceiver](perceiver.md) (learned vectors read an input), [CLIP](clip.md)
  (images and texts), [GPT-3](gpt.md) (examples in the prompt), Chinchilla (the language models),
  Frozen (images as input of a frozen language model).
- **Successors:** OpenFlamingo, IDEFICS, Otter, Llama 3.2 Vision; [BLIP-2](blip-2.md) keeps the
  frozen parts and the learned queries.

## Strengths and weaknesses

### Strengths

- Learns tasks from a few examples in the prompt, better than models fine-tuned on thousands for
  some.
- The language model keeps its abilities, because it is not changed.
- Any number of images, whose cost does not grow with their resolution.
- Handles images, videos and conversations with the same network.

### Weaknesses

- The new layers are large: 10B parameters for Flamingo-80B.
- Classifies images worse than contrastive models such as CLIP.
- More examples in the prompt cost more time, and beyond a few dozen the method scales poorly (§5).
- OpenFlamingo is clearly weaker at questions that need knowledge or reading.
- Inherits invented facts and biases from its language model.

## SiNND

```sinnd
import std.nn

layer VisionBlock(x: [N, L, D]; heads: int) -> (y: [N, L, D]) {
    """Block of CLIP: attention and a feed-forward network with quick GELU, normalized before."""
    x = x + MultiHeadAttention(LayerNorm(x); heads)
    y = x + Linear(QuickGELU(Linear(LayerNorm(x), out=4D)), out=D)
}

layer VisionEncoder(img: [M, 3, H, W]; patch: int, width: int, layers: int, heads: int)
    -> (y: [M, (H / patch) * (W / patch), width]) {
    """
    The frozen vision transformer of CLIP. The states of the patches after the last block are the
    features, without the normalization that CLIP applies to the class token.
    """
    param class_token: [1, width]
    param positions: [(H / patch) * (W / patch) + 1, width]
    x = Conv(img, out=width, kernel=patch, stride=patch, use_bias=false)
    x = Rearrange(x, [M, width, h, w], [M, (h, w), width])
    x = LayerNorm(Concat(Expand(class_token, [M, 1, width]), x, axis=1) .+ positions)
    for i in 0:layers {
        x = VisionBlock(x; heads)
    }
    y = x[:, 1:end]
}

layer FeedForward(x: [N, T, D]) -> (y: [N, T, D]) {
    """Layer normalization and two linear layers without biases."""
    y = Linear(GELU(Linear(LayerNorm(x), out=4D, use_bias=false)), out=D, use_bias=false)
}

layer PerceiverResampler(x: [M, S, D]; latents: int, layers: int, heads: int, head_dim: int) -> (y: [M, latents, D]) {
    """
    Turns any number of features of an image into `latents` visual tokens: learned vectors read
    the features and themselves several times.
    """
    param start: [latents, D]
    let E = heads * head_dim
    y = Expand(start, [M, latents, D])
    for i in 0:layers {
        f = LayerNorm(x)
        z = LayerNorm(y)
        q = Linear(z, out=E, use_bias=false)
        (k, v) = Split(Linear(Concat(f, z, axis=1), out=2E, use_bias=false), (E, E), axis=2)
        y = y + Linear(ScaledDotProductAttention(q, k, v; heads), out=D, use_bias=false)
        y = y + FeedForward(y)
    }
    y = LayerNorm(y)
}

layer GatedCrossAttention(x: [N, T, D], media: [N, S, C], mask: [N, 1, T, S], seen: [N, T, 1]; heads: int,
                          head_dim: int) -> (y: [N, T, D]) {
    """
    The new layer before a block of the language model (GATED XATTN-DENSE): attention of the text
    to the visual tokens and a feed-forward network. Both pass a gate `tanh(a)` whose `a` starts
    at 0, so that the training starts from the unchanged language model.

    Args:
        seen: 0 for the text before the first image, which reads nothing.
    """
    param attention_gate: [1]
    param dense_gate: [1]
    let E = heads * head_dim
    q = Linear(LayerNorm(x), out=E, use_bias=false)
    (k, v) = Split(Linear(media, out=2E, use_bias=false), (E, E), axis=2)
    h = Linear(ScaledDotProductAttention(q, k, v, mask; heads), out=D, use_bias=false)
    x = x + tanh(attention_gate) .* seen .* h
    y = x + tanh(dense_gate) .* FeedForward(x)
}

layer LanguageBlock(x: [N, T, D], alibi: [H, T, T]; heads: int) -> (y: [N, T, D]) {
    """Frozen block of MPT-1B: no biases, normalized queries and keys, ALiBi instead of positions."""
    (q, k, v) = Split(Linear(LayerNorm(x, use_bias=false), out=3D, use_bias=false), (D, D, D), axis=2)
    q = LayerNorm(q, use_bias=false)
    k = LayerNorm(k, use_bias=false)
    x = x + Linear(ScaledDotProductAttention(q, k, v, alibi; heads, causal=true), out=D, use_bias=false)
    y = x + Linear(GELU(Linear(LayerNorm(x, use_bias=false), out=4D, use_bias=false)), out=D, use_bias=false)
}

layer See(images: [N, M, 3, H, W]; patch: int, width: int, layers: int, heads: int, latents: int)
    -> (media: [N, M * latents, width]) {
    """Every image is encoded on its own and gives `latents` visual tokens."""
    x = VisionEncoder(Rearrange(images, [N, M, RGB, H, W], [(N, M), RGB, H, W]); patch, width, layers, heads)
    x = PerceiverResampler(x; latents, layers=6, heads=8, head_dim=64)
    media = Rearrange(x, [(N, M), latents, width], [N, (M, latents), width])
}

layer Language(@dtype(:int64) ids: [N, T], media: [N, S, C], words: [V, D]; layers: int, heads: int, every: int,
               latents: int, image: int) -> (y: [N, T, D]) {
    """
    The language model with a cross-attention before every `every`-th block. A token reads only
    the last image before it, which its number of <image> tokens so far tells.
    """
    count = CumSum(Where(ids .== image, 1, 0), axis=1)
    owner = FloorDiv(arange(S), latents) + 1
    seen = Unsqueeze(Where(count .> 0, 1.0, 0.0), axis=2)
    own = (Unsqueeze(count, axis=2) .== owner) .| (Unsqueeze(count, axis=2) .== 0)
    mask = Unsqueeze(Where(own, 0.0, -inf), axis=1)
    alibi = AlibiBias(; heads, rows=T)()
    y = Gather(words, ids)
    for i in 0:layers {
        if (i + 1) % every == 0 {
            y = GatedCrossAttention(y, media, mask, seen; heads=8, head_dim=64)
        }
        y = LanguageBlock(y, alibi; heads)
    }
    y = LayerNorm(y, use_bias=false)
}

model Flamingo(images: [N, M, 3, resolution, resolution], @dtype(:int64) ids: [N, T]; resolution: int = 224,
               patch: int = 14, width: int = 1024, vision_layers: int = 24, vision_heads: int = 16,
               latents: int = 64, vocab: int = 50280, dim: int = 2048, layers: int = 24, heads: int = 16,
               every: int = 1, image: int = 50278) -> (logits: [N, T, vocab]) {
    """
    OpenFlamingo-3B: CLIP ViT-L/14, the resampler and MPT-1B. `ids` holds one <image> token for
    each of the `M` images; `logits[:, t]` scores the token after `ids[:, t]`.
    """
    param words: [vocab, dim]
    media = See(images; patch, width, layers=vision_layers, heads=vision_heads, latents)
    logits = Language(ids, media, words; layers, heads, every, latents, image) * words'
}

model FlamingoGenerate(images: [N, M, 3, resolution, resolution], @dtype(:int64) prompt: [N, P];
                       resolution: int = 224, patch: int = 14, width: int = 1024, vision_layers: int = 24,
                       vision_heads: int = 16, latents: int = 64, vocab: int = 50280, dim: int = 2048,
                       layers: int = 24, heads: int = 16, every: int = 1, image: int = 50278,
                       max_new: int = 20, eos: int = 50277) -> (output: [N, P + max_new]) {
    """
    Continues the prompt, such as some images with captions and a last image without one, with the
    most probable tokens until <|endofchunk|> or by `max_new` tokens.
    """
    param words: [vocab, dim]
    let language = Language(; layers, heads, every, latents, image)
    media = See(images; patch, width, layers=vision_layers, heads=vision_heads, latents)
    tokens = Concat(prompt, Expand(arange(eos + 1, start=eos), [N, max_new]), axis=1)
    ended = full([N], false)
    step = arange(P + 1, start=P)
    while !All(ended), max=max_new {
        # the causal model reads the whole text again instead of keeping its keys and values
        y = Gather(language(tokens, media, words), step[0] - 1, axis=1)
        token = Where(ended, eos, ArgMax(y * words', axis=-1))
        tokens = Where(arange(P + max_new) .== step, Unsqueeze(token, axis=1), tokens)
        ended = ended .| (token .== eos)
        step = step + 1
    }
    output = tokens
}
```

- **Fidelity:** faithful to OpenFlamingo-3B: vision encoder, resampler, new layers and language
  model as in the official code. `every=2` or `4` gives the other intervals of the new layers. Left
  out: videos, scaling of the images, the tokenizer and padding of prompts of different lengths.
- **Checked:** with the released weights of all three parts against a transcription of the official
  code of OpenFlamingo, MPT-1B and `open_clip`. The scores for two texts with three images each
  agree within 0.0004 (values up to 145). `FlamingoGenerate` gives the same tokens: after the images
  and captions of two cats and a bathroom sink it continues the third caption "An image of" with "a
  Thanksgiving table."
- **Features of the image:** the official code takes the patches before the last normalization of
  CLIP. Later versions of `open_clip` (2.24 and newer) return them after it. The block follows the
  versions from the time of the training (2.16 to 2.20). The difference is small: for two captions
  of a photo the log probability changes by less than 0.3, in either direction.
- **Generation:** `FlamingoGenerate` takes the most probable token, not a beam search, and reads the
  whole text again for every token.
- **Parameters:** 2,558,328,880: vision encoder 303,177,728, resampler 63,019,008, new layers
  881,000,496, language model 1,208,158,208 and the word table 102,973,440. The released file holds
  the 1,046,992,944 trained ones.
- **Std ops:** `MultiHeadAttention`, `LayerNorm`, `Linear`, `QuickGELU`, `Conv`, `Rearrange`,
  `Concat`, `Expand`, `GELU`, `Split`, `ScaledDotProductAttention`, `tanh`, `CumSum`, `Where`,
  `FloorDiv`, `arange`, `Unsqueeze`, `AlibiBias`, `Gather`, `full`, `All`, `ArgMax`.
- **Local layers:** `VisionBlock`, `VisionEncoder`, `FeedForward`, `PerceiverResampler`,
  `GatedCrossAttention`, `LanguageBlock`, `See` and `Language`.
- **ONNX:** exports with `sinnd-onnx`, 1,366 nodes for `Flamingo` and 1,406 for `FlamingoGenerate`
  (a `Loop` over the tokens). The weights are above 2 GB, so they need `--external-data` or
  `--weights inputs`.

## References

- **Paper:** Jean-Baptiste Alayrac, Jeff Donahue, Pauline Luc, Antoine Miech, Iain Barr, et al.,
  "Flamingo: a Visual Language Model for Few-Shot Learning", NeurIPS 2022.
  <https://arxiv.org/abs/2204.14198>
- **Paper (OpenFlamingo):** Anas Awadalla, Irena Gao, Josh Gardner, Jack Hessel, Yusuf Hanafy, et
  al., "OpenFlamingo: An Open-Source Framework for Training Large Autoregressive Vision-Language
  Models", 2023. <https://arxiv.org/abs/2308.01390>
- **Code:** <https://github.com/mlfoundations/open_flamingo>
- **Reference implementation:** the official code with the weights at
  <https://huggingface.co/openflamingo/OpenFlamingo-3B-vitl-mpt1b>, the language model at
  <https://huggingface.co/anas-awadalla/mpt-1b-redpajama-200b>
- **Further reading:** Hugo Laurençon et al., "OBELICS: An Open Web-Scale Filtered Dataset of
  Interleaved Image-Text Documents", 2023, <https://arxiv.org/abs/2306.16527>; Aaron Grattafiori et
  al., "The Llama 3 Herd of Models", 2024, <https://arxiv.org/abs/2407.21783>
