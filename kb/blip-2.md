---
name: BLIP-2
authors: [Junnan Li, Dongxu Li, Silvio Savarese, Steven Hoi]
organization: [Salesforce Research]
published: 2023-01-30
venue: ICML 2023
field: multimodal
fields: [language]
tags: [transformer, vision-language, q-former, learned-queries, frozen-backbone, contrastive, image-captioning, visual-question-answering, autoregressive]
parameters:
  ViT-L OPT-2.7B: 3.1B
  ViT-g OPT-2.7B: 3.8B
  ViT-g OPT-6.7B: 7.8B
  ViT-L FlanT5-XL: 3.4B
  ViT-g FlanT5-XL: 4.1B
  ViT-g FlanT5-XXL: 12.1B
license: BSD-3-Clause (code), MIT (weights with OPT, as stated on Hugging Face)
sinnd: faithful
---

# BLIP-2

BLIP-2 connects two finished models that stay frozen, an image encoder and a language model, by a
small Transformer between them. This Q-Former condenses an image into 32 vectors that the language
model reads like words. With 188 million trained parameters it beat Flamingo-80B, which trains 10.2
billion, at questions about images.

## Purpose and applications

Training a large model for images and text from scratch is expensive, and good image encoders and
language models already exist. Fine-tuning a language model on images makes it forget. BLIP-2 leaves
both unchanged and trains only the connection.

It writes captions, answers questions and follows simple instructions about an image. The first
stage alone compares images with texts for search.

## Key innovations

- **Q-Former** (§3.1): 32 learned queries pass through a BERT with cross-attention to the image in
  every second layer. Their output has a fixed small size, whatever the image encoder.
- **First learn what matters in images, then talk** (§3.2, §3.3): stage 1 trains the Q-Former with
  pairs of image and text, without a language model. Stage 2 connects it to the language model.
  Without stage 1 the results are much worse, and OPT forgets during the training.
- **One network, three tasks by three masks** (§3.2): in stage 1 queries and text share the
  self-attention. They are kept apart for contrastive learning, see each other for matching, and the
  text sees the queries and its own past for captioning.

## Architecture

Reference variant: ViT-g with OPT-2.7B. `T` is the number of tokens of the text.

| Stage | Operation | Output shape |
|---|---|---|
| Image | 224 x 224 pixels | `[N, 3, 224, 224]` |
| Image encoder | EVA-CLIP ViT-g/14, frozen, 39 of its 40 blocks with 16 heads | `[N, 257, 1408]` |
| Q-Former | 12 layers with 12 heads; layers 0, 2, 4, 6, 8 and 10 read the image | `[N, 32, 768]` |
| Connection | linear layer | `[N, 32, 2560]` |
| Language model | OPT-2.7B, frozen, 32 layers, on the 32 vectors and the text | `[N, 32 + T, 2560]` |
| Scores | product with the word table | `[N, T, 50304]` |

The **Q-Former** starts from BERT base; only the cross-attention is new. It has two feed-forward
networks per layer, one for the queries and one for the text, while the self-attention is shared. In
stage 2 no text enters, so the parts for the text are dropped.

In **stage 1** the similarity of an image and a text is that of the best of the 32 queries with the
vector of the text. For the matching, queries and text run together, a linear layer judges every
query, and the mean counts.

With **FlanT5** in place of OPT the 32 vectors stand before the text in the encoder, and the decoder
writes the answer.

At **use** OPT gets the prompt `Question: ... Answer:` or no prompt at all for a caption, and writes
until the end of the line. The authors search with a beam of 5.

## Features

- **Input:** one image of 224 x 224 pixels and an optional prompt. The model for captions of COCO
  uses larger images.
- **Output:** text, or in stage 1 a similarity and a probability of matching.
- **Cost of an image:** 32 tokens for the language model.
- **Exchangeable parts:** tested with two image encoders and two families of language models; only
  the connection is trained again.
- **Checkpoints:** stage 1, and stage 2 with OPT-2.7B, OPT-6.7B, FlanT5-XL and FlanT5-XXL, some also
  fine-tuned for captions.

## Compute and data

- **Training data:** 129 million images as in BLIP, 115 million of them from LAION-400M, with
  synthetic captions: of ten by BLIP large and the original text, the best two by CLIP are kept.
- **Training cost:** 250,000 steps in stage 1 and 80,000 in stage 2. The largest model takes less
  than 6 and less than 3 days on 16 A100 GPUs with 40 GB.
- **Results, questions without fine-tuning (VQAv2 test-dev):** 52.3% with ViT-g and OPT-2.7B, 52.6%
  with OPT-6.7B, 63.0% with FlanT5-XL and 65.0% with FlanT5-XXL; Flamingo-80B 56.3%.
- **Results, questions with fine-tuning (VQAv2 test-dev):** 81.59% with OPT-2.7B, 82.19% with
  OPT-6.7B.
- **Results, captions:** fine-tuned on COCO, OPT-2.7B reaches 145.8 CIDEr there, and FlanT5-XL 121.6
  on NoCaps.
- **Results, search (Flickr30K after fine-tuning on COCO):** the right text first in 97.6% of the
  cases, the right image in 89.7%.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| BLIP | 2022 | the predecessor, all parts trained together; cleans its web data with its own captions | — |
| BLIP-2 with ViT-L | 2023 | CLIP ViT-L/14, also without its last block | — |
| BLIP-2 with FlanT5 | 2023 | encoder-decoder language model that was trained on instructions | [T5](t5.md) |
| InstructBLIP | 2023 | the Q-Former also reads the instruction, so it looks for what is asked; trained on 13 data sets, with FlanT5 or Vicuna | — |
| MiniGPT-4 | 2023 | keeps the trained Q-Former and trains only a linear layer to Vicuna | — |
| LLaVA | 2023 | no Q-Former: every patch becomes a token | [LLaVA](llava.md) |

## Lineage

- **Predecessors:** BLIP and ALBEF (tasks of stage 1), [BERT](bert.md) (start of the Q-Former),
  [CLIP](clip.md) and EVA-CLIP (image encoders), [Perceiver](perceiver.md) and
  [Flamingo](flamingo.md) (learned queries, frozen language model), OPT and [T5](t5.md) (language
  models).
- **Successors:** InstructBLIP, MiniGPT-4; the first version of [Qwen-VL](qwen-vl.md) also reads the
  image with learned queries. [LLaVA](llava.md) showed that a small network without queries can be
  enough.

## Strengths and weaknesses

### Strengths

- Trains 54 times fewer parameters than Flamingo-80B and is 8.7 points better on VQAv2.
- An image costs the language model only 32 tokens.
- Better encoders and language models can be plugged in without a new method.
- Stage 1 is a strong model for searching images and texts.

### Weaknesses

- 32 vectors lose details, which hurts with small text and exact places.
- More examples in the prompt do not help: the training data have one image per text (§5).
- Below Flamingo-80B at questions that need world knowledge (OK-VQA 45.9 against 50.6%).
- Takes over errors and biases of the frozen language model.
- With OPT it hardly follows instructions; the versions with FlanT5 are much better.

## SiNND

```sinnd
import std.nn

layer VisionAttention(x: [N, L, D]; heads: int) -> (y: [N, L, D]) {
    """Self-attention whose keys have no bias."""
    q = Linear(x, out=D)
    k = Linear(x, out=D, use_bias=false)
    v = Linear(x, out=D)
    y = Linear(ScaledDotProductAttention(q, k, v; heads), out=D)
}

layer VisionEncoder(img: [N, 3, H, W]; patch: int, width: int, layers: int, heads: int, hidden: int)
    -> (y: [N, (H / patch) * (W / patch) + 1, width]) {
    """The frozen ViT-g/14 of EVA-CLIP without its last block; every patch and the class token are kept."""
    param class_token: [1, width]
    param positions: [(H / patch) * (W / patch) + 1, width]
    y = PatchEmbed(img; dim=width, patch)
    y = Concat(Expand(class_token, [N, 1, width]), y, axis=1) .+ positions
    for i in 0:layers {
        y = y + VisionAttention(LayerNorm(y, eps=1e-6); heads)
        y = y + MLP(LayerNorm(y, eps=1e-6); hidden)
    }
    y = LayerNorm(y)
}

layer Enter(x: [N, L, D]) -> (y: [N, L, D]) {
    """Normalization of the embeddings, shared by queries and text."""
    y = LayerNorm(x, eps=1e-12)
}

layer Attend(x: [N, L, D], mask = nothing; heads: int) -> (y: [N, L, D]) {
    """Self-attention of BERT, normalized after its residual."""
    y = LayerNorm(x + MultiHeadAttention(x; mask, heads), eps=1e-12)
}

layer Read(x: [N, Q, D], image: [N, S, C]; heads: int) -> (y: [N, Q, D]) {
    """The queries read the features of the image, in every second layer."""
    h = ScaledDotProductAttention(Linear(x, out=D), Linear(image, out=D), Linear(image, out=D); heads)
    y = LayerNorm(x + Linear(h, out=D), eps=1e-12)
}

layer Feed(x: [N, L, D]; hidden: int) -> (y: [N, L, D]) {
    """Feed-forward network of BERT, normalized after its residual."""
    y = LayerNorm(x + MLP(x; hidden), eps=1e-12)
}

layer QFormer(image: [N, S, C]; queries: int, width: int, layers: int, heads: int, hidden: int)
    -> (y: [N, queries, width]) {
    """The Q-Former without text: learned queries collect what the image shows in `queries` vectors."""
    param query: [queries, width]
    y = Enter(Expand(query, [N, queries, width]))
    for i in 0:layers {
        y = Attend(y; heads)
        if i % 2 == 0 {
            y = Read(y, image; heads)
        }
        y = Feed(y; hidden)
    }
}

layer OPT(x: [N, T, D]; layers: int, heads: int, positions: int) -> (y: [N, T, D]) {
    """The frozen language model from the embeddings on. The first two rows of the positions are unused."""
    y = x .+ Embedding(arange(T + 2, start=2); num=positions + 2, dim=D)
    for i in 0:layers {
        y = y + MultiHeadAttention(LayerNorm(y); heads, causal=true)
        y = y + MLP(LayerNorm(y), hidden=4D, act=ReLU)
    }
    y = LayerNorm(y)
}

model BLIP2Match(img: [N, 3, resolution, resolution], @dtype(:int64) ids: [N, T], @dtype(:int64) mask: [N, T];
                 resolution: int = 224, patch: int = 14, vision: int = 1408, vision_layers: int = 39,
                 vision_heads: int = 16, vision_hidden: int = 6144, queries: int = 32, width: int = 768,
                 layers: int = 12, heads: int = 12, hidden: int = 3072, vocab: int = 30523,
                 positions: int = 512, embed: int = 256) -> (similarity: [N, N], match: [N]) {
    """
    Stage 1: the whole Q-Former. Queries and text share the self-attention and have feed-forward
    networks of their own; only the queries read the image.

    `similarity` compares every image with every text, each encoded alone (contrastive learning).
    `match` is the probability that an image and its text belong together, encoded together.
    """
    param query: [queries, width]
    image = VisionEncoder(img; patch, width=vision, layers=vision_layers, heads=vision_heads, hidden=vision_hidden)
    let enter = Enter
    let attend = for i in 0:layers {
        yield Attend(; heads)
    }
    let read = for i in 0:layers ÷ 2 {
        yield Read(; heads)
    }
    let feed_query = for i in 0:layers {
        yield Feed(; hidden)
    }
    let feed_text = for i in 0:layers {
        yield Feed(; hidden)
    }
    start = Expand(query, [N, queries, width])
    words = Embedding(ids; num=vocab, dim=width) .+ Embedding(arange(T); num=positions, dim=width)
    hidden_text = Where(Unsqueeze(Unsqueeze(mask, axis=1), axis=1) .== 0, -inf, 0.0)
    group "Image alone" {
        q = enter(start)
        for i in 0:layers {
            q = attend[i](q)
            if i % 2 == 0 {
                q = read[i ÷ 2](q, image)
            }
            q = feed_query[i](q)
        }
    }
    group "Text alone" {
        t = enter(words)
        for i in 0:layers {
            t = feed_text[i](attend[i](t, Expand(hidden_text, [N, 1, T, T])))
        }
        t: [N, T, width]
    }
    a = L2Normalize(Linear(q, out=embed))
    b = L2Normalize(Linear(t[:, 0], out=embed))
    # the query that fits the text best counts
    similarity = Max(a * b', axes=(1,))
    group "Together" {
        let L = queries + T
        bias = Concat(zeros([N, 1, 1, queries]), hidden_text, axis=3)
        x = enter(Concat(start, words, axis=1))
        q = x[:, 0:queries]
        t = x[:, queries:L]
        for i in 0:layers {
            x = attend[i](Concat(q, t, axis=1), Expand(bias, [N, 1, L, L]))
            x: [N, L, width]
            q = x[:, 0:queries]
            if i % 2 == 0 {
                q = read[i ÷ 2](q, image)
            }
            q = feed_query[i](q)
            t = feed_text[i](x[:, queries:L])
        }
    }
    match = Softmax(Mean(Linear(q, out=2), axes=(1,)))[:, 1]
}

model BLIP2(img: [N, 3, resolution, resolution], @dtype(:int64) ids: [N, T]; resolution: int = 224,
            patch: int = 14, vision: int = 1408, vision_layers: int = 39, vision_heads: int = 16,
            vision_hidden: int = 6144, queries: int = 32, width: int = 768, query_layers: int = 12,
            query_heads: int = 12, query_hidden: int = 3072, vocab: int = 50304, dim: int = 2560,
            layers: int = 32, heads: int = 32, positions: int = 2048) -> (logits: [N, T, vocab]) {
    """
    Stage 2 with ViT-g and OPT-2.7B: the output of the Q-Former, as wide as the word vectors, stands
    before the text. `logits[:, t]` scores the token after `ids[:, t]`; the text starts with </s>.
    """
    param words: [vocab, dim]
    image = VisionEncoder(img; patch, width=vision, layers=vision_layers, heads=vision_heads, hidden=vision_hidden)
    z = QFormer(image; queries, width, layers=query_layers, heads=query_heads, hidden=query_hidden)
    y = OPT(Concat(Linear(z, out=dim), Gather(words, ids), axis=1); layers, heads, positions)
    logits = y[:, queries:queries + T] * words'
}

model BLIP2Generate(img: [N, 3, resolution, resolution], @dtype(:int64) prompt: [N, P]; resolution: int = 224,
                    patch: int = 14, vision: int = 1408, vision_layers: int = 39, vision_heads: int = 16,
                    vision_hidden: int = 6144, queries: int = 32, width: int = 768, query_layers: int = 12,
                    query_heads: int = 12, query_hidden: int = 3072, vocab: int = 50304, dim: int = 2560,
                    layers: int = 32, heads: int = 32, positions: int = 2048, max_new: int = 30, pad: int = 1,
                    eos: int = 50118) -> (output: [N, P + max_new]) {
    """
    Describes the image (`prompt` is only </s>) or answers a question (`Question: ... Answer:`) with
    the most probable tokens until the end of the line or by `max_new` tokens.
    """
    param words: [vocab, dim]
    let opt = OPT(; layers, heads, positions)
    image = VisionEncoder(img; patch, width=vision, layers=vision_layers, heads=vision_heads, hidden=vision_hidden)
    z = QFormer(image; queries, width, layers=query_layers, heads=query_heads, hidden=query_hidden)
    z = Linear(z, out=dim)
    tokens = Concat(prompt, Expand(arange(pad + 1, start=pad), [N, max_new]), axis=1)
    ended = full([N], false)
    step = arange(P + 1, start=P)
    while !All(ended), max=max_new {
        # the causal decoder reads everything again instead of keeping its keys and values
        y = opt(Concat(z, Gather(words, tokens), axis=1))
        token = ArgMax(Gather(y, queries + step[0] - 1, axis=1) * words', axis=-1)
        token = Where(ended, pad, token)
        tokens = Where(arange(P + max_new) .== step, Unsqueeze(token, axis=1), tokens)
        ended = ended .| (token .== eos)
        step = step + 1
    }
    output = tokens
}
```

- **Fidelity:** faithful: `BLIP2Match` is stage 1 with contrastive similarity and matching, `BLIP2`
  stage 2 with ViT-g and OPT-2.7B, and `BLIP2Generate` writes the text. OPT-6.7B has `dim=4096`.
  Left out: scaling of the image, tokenizers, the captioning task of stage 1 and FlanT5.
- **Checked:** with the released weights against `Blip2ForConditionalGeneration` and
  `Blip2ForImageTextRetrieval` of `transformers`. The scores agree within 0.00004 (values up to 22),
  similarities and probabilities within 1e-6. `BLIP2Generate` writes the same text: "two cats laying
  on a couch", "a bathroom with a sink and a mirror" and, asked for the number of cats, "two".
  `BLIP2Match` gives the caption of the cats a probability of 0.9997 and a false one 0.00003. The
  weights of stage 2 came from a copy in half precision, whose word table lacks the last 32 unused
  rows (`vocab=50272`).
- **Last normalization of the image encoder:** the official code uses an `eps` of 1e-5,
  `transformers` 1e-6. The block follows the official code, and the comparison sets the same value
  there.
- **Generation:** the most probable token instead of a beam search; the decoder reads the whole text
  again for every token.
- **Parameters:** 3,744,706,944 for `BLIP2`: image encoder 985,897,344, Q-Former with queries
  105,162,240, linear layer 1,968,640, OPT 2,651,678,720. The file on Hugging Face has 54,912 more,
  biases of the keys in the image encoder that are always 0. `BLIP2Match` has 1,171,977,346.
- **Std ops:** `Linear`, `ScaledDotProductAttention`, `PatchEmbed`, `Concat`, `Expand`, `LayerNorm`,
  `MLP`, `MultiHeadAttention`, `Embedding`, `arange`, `ReLU`, `Where`, `Unsqueeze`, `L2Normalize`,
  `Max`, `zeros`, `Softmax`, `Mean`, `Gather`, `full`, `All`, `ArgMax`.
- **Local layers:** `VisionAttention`, `VisionEncoder`, `Enter`, `Attend`, `Read`, `Feed`, `QFormer`
  and `OPT`.
- **ONNX:** exports with `sinnd-onnx`, 1,560 nodes for `BLIP2`, 1,600 for `BLIP2Generate` (a `Loop`
  over the tokens) and 1,662 for `BLIP2Match`. The weights are above 2 GB, so they need
  `--external-data` or `--weights inputs`.

## References

- **Paper:** Junnan Li, Dongxu Li, Silvio Savarese, Steven Hoi, "BLIP-2: Bootstrapping
  Language-Image Pre-training with Frozen Image Encoders and Large Language Models", ICML 2023.
  <https://arxiv.org/abs/2301.12597>
- **Code:** <https://github.com/salesforce/LAVIS/tree/main/projects/blip2>
- **Reference implementation:** `transformers` `Blip2ForConditionalGeneration` with the weights at
  <https://huggingface.co/Salesforce/blip2-opt-2.7b>, `Blip2ForImageTextRetrieval` with those at
  <https://huggingface.co/Salesforce/blip2-itm-vit-g>
- **Further reading:** Junnan Li, Dongxu Li, Caiming Xiong, Steven Hoi, "BLIP: Bootstrapping
  Language-Image Pre-training for Unified Vision-Language Understanding and Generation", ICML 2022,
  <https://arxiv.org/abs/2201.12086>; Wenliang Dai et al., "InstructBLIP: Towards General-purpose
  Vision-Language Models with Instruction Tuning", NeurIPS 2023, <https://arxiv.org/abs/2305.06500>;
  Deyao Zhu et al., "MiniGPT-4: Enhancing Vision-Language Understanding with Advanced Large Language
  Models", 2023, <https://arxiv.org/abs/2304.10592>
