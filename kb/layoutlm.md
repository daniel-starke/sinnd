---
name: LayoutLM
aliases: [LayoutLMv2, LayoutLMv3]
authors: [Yiheng Xu, Minghao Li, Lei Cui, Shaohan Huang, Furu Wei, et al.]
organization: [Microsoft Research Asia, Harbin Institute of Technology, Beihang University]
published: 2019-12-31
venue: KDD 2020
field: multimodal
fields: [language, vision/dense]
tags: [transformer, encoder, document-ai, layout, relative-position-bias, masked-language-model, masked-image-modeling, self-supervised]
parameters:
  LayoutLM base: 113M
  LayoutLM large: 343M
  LayoutLMv2 base: 200M
  LayoutLMv2 large: 426M
  LayoutLMv3 base: 133M
  LayoutLMv3 large: 368M
license: MIT (code and LayoutLM), CC BY-NC-SA 4.0 (weights of LayoutLMv2 and v3)
sinnd: faithful
---

# LayoutLM

LayoutLM is BERT for scanned pages: besides the words it reads where they stand. Every token carries
the box of its word, and later versions add the picture of the page. With the weights pre-trained on
millions of documents, small sets of labeled forms are enough to learn which text is a question, an
answer or a header.

## Purpose and applications

In a form or an invoice the meaning of a word depends on its place: a number below "Total" is an
amount. Language models see only the sequence of the words, image models hardly read them. LayoutLM
learns from both, on top of a program for text recognition (OCR) that delivers the words and their
boxes.

It is fine-tuned for tasks on documents: labeling the fields of forms (FUNSD) and receipts (CORD,
SROIE), sorting scanned pages (RVL-CDIP), answering questions about a page (DocVQA) and, with
LayoutLMv3, finding the blocks of a page from its image alone (PubLayNet).

## Key innovations

- **Position on the page as an embedding** (LayoutLM, §2.2): the coordinates of the box of a word,
  scaled to 0 to 1000, are looked up in tables and added to the embedding of the word.
- **Masked words with visible boxes** (LayoutLM, §2.3): in the pre-training words are hidden but
  their boxes stay, so the model learns what usually stands at a place.
- **Spatial attention bias** (LayoutLMv2, §2.1): a learned number per head for the distance of two
  tokens in the text, one for the horizontal and one for the vertical distance on the page, shared
  by all layers.
- **The same task for words and patches** (LayoutLMv3, §2.2): the image enters as linear patches
  without a CNN. The model restores hidden words and hidden patches, and says for a word whether its
  patch is hidden.

## Architecture

Reference variant: LayoutLMv3 base with the labels of FUNSD. `T` is the number of tokens, at most
512, `L = T + 197`.

| Stage | Operation | Output shape |
|---|---|---|
| Input | tokens, boxes `(x0, y0, x1, y1)`, page image | `[N, T]`, `[N, T, 4]`, `[N, 3, 224, 224]` |
| Text | word, position and token type, plus six box vectors of 128 joined to 768; normalized | `[N, T, 768]` |
| Image | patches of 16 x 16 pixels, class token, learned positions; normalized | `[N, 197, 768]` |
| Bias | distances in the text (32 buckets), of the left and of the bottom sides (64 buckets each) | `[N, 12, L, L]` |
| Encoder | 12 layers of self-attention with the bias and a feed-forward network of 3,072 | `[N, L, 768]` |
| Labels | linear layer on the states of the text | `[N, T, 7]` |

The **boxes** give six vectors: left, top, right, bottom, height and width. In LayoutLM each is as
wide as the model and all are added; in LayoutLMv2 and v3 they are parts of one vector. LayoutLMv3
uses the box of the whole line or field for each of its words (segment-level positions).

The **bias** compares the left side `x0` and the bottom side `y1` of two boxes. The patches have the
boxes of a grid of 14 x 14, the class token has (1, 1, 999, 999). The sum of the three numbers is
divided by the square root of 64, the width of a head. Text and image each count their positions
from 0.

**LayoutLM** is BERT with the box vectors. For the classification of pages and for forms it can also
read features of the image at every box, from a Faster R-CNN. **LayoutLMv2** joins 49 features of a
ResNeXt-101-FPN, a grid of 7 x 7, with the tokens of the text.

## Features

- **Inputs:** words and boxes from an OCR program; LayoutLMv3 also takes the page at 224 x 224
  pixels.
- **Length:** 512 tokens; longer pages are split.
- **Outputs:** a state for every token. Fine-tuning adds a small head for labels, for the start and
  end of an answer, or for the class of the page.
- **Languages:** English; LayoutXLM and a Chinese LayoutLMv3 cover others.
- **Checkpoints:** LayoutLM and LayoutLMv3 in base and large, LayoutLMv2 base and large. The weights
  of LayoutLMv2 and v3 may not be used commercially.

## Compute and data

- **Training data:** the IIT-CDIP Test Collection 1.0 of letters, memos, forms, invoices and other
  papers: over 6 million scanned documents with over 11 million images. LayoutLMv3 trains on 11
  million pages.
- **Training cost:** LayoutLM: 8 V100 GPUs, 80 hours per epoch for base and nearly 170 for large.
  LayoutLMv3: 500,000 steps with 2,048 pages each.
- **Results, forms (FUNSD, F1):** LayoutLM base 78.66, with image features 79.27; LayoutLMv2 base
  82.76, large 84.20; LayoutLMv3 base 90.29, large 92.08. Only LayoutLMv3 uses the boxes of whole
  segments, which may help on this set, as the authors note.
- **Results, page classes (RVL-CDIP):** LayoutLM base with image features 94.42%, LayoutLMv2 base
  95.25%, LayoutLMv3 base 95.44%, large 95.93%.
- **Results, questions (DocVQA, ANLS):** LayoutLMv2 base 78.08, LayoutLMv3 base 78.76, large 83.37.
- **Results, page layout (PubLayNet):** LayoutLMv3 base as the backbone of a Cascade R-CNN reaches
  95.1 mAP.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| LayoutLMv2 | 2020 | 49 features of a CNN as visual tokens, spatial attention bias; also learns whether the image of a line is covered and whether text and page belong together | — |
| LayoutXLM | 2021 | LayoutLMv2 for 53 languages, tested on forms in seven of them (XFUND) | — |
| LayoutLMv3 | 2022 | patches instead of a CNN, starts from RoBERTa, hides words and patches | — |
| LayoutLMv3 large | 2022 | 24 layers, width 1,024, 16 heads; box vectors of 171 and 170 | — |
| LayoutLMv3-Chinese | 2022 | trained on 50 million Chinese pages; F1 of 99.21 on exam papers (EPHOIE) | — |
| Donut | 2021 | reads the image without an OCR program and writes the fields as text | [Donut](donut.md) |

## Lineage

- **Predecessors:** [BERT](bert.md) (encoder and masked words), RoBERTa (start of LayoutLMv3),
  [T5](t5.md) (buckets of distances), [Vision Transformer](vision-transformer.md) (patches),
  [BEiT](beit.md) (hidden patches with discrete targets).
- **Successors:** LayoutXLM; [Donut](donut.md) answers the same questions without OCR.

## Strengths and weaknesses

### Strengths

- Understands forms and receipts better than text models of the same size: 78.66 against 60.26 for
  BERT base on FUNSD.
- LayoutLMv3 needs no CNN and no object detector and has fewer parameters than LayoutLMv2.
- Every label belongs to a word with a known place on the page.
- Fine-tunes on small sets: FUNSD has 149 training pages.

### Weaknesses

- Depends on an OCR program; its errors cannot be repaired later.
- At most 512 tokens and a page image of 224 x 224 pixels, in which small print is not readable.
- The result depends on how the boxes are given, by word or by segment.
- Labels and copies text, but writes none.
- The weights of LayoutLMv2 and v3 exclude commercial use.

## SiNND

```sinnd
import std.nn

layer BoxEmbedding(@dtype(:int64) boxes: [N, T, 4]; dim: int, extent: int = dim)
    -> (left: [N, T, dim], top: [N, T, dim], right: [N, T, dim], bottom: [N, T, dim],
        height: [N, T, extent], width: [N, T, extent]) {
    """
    Vectors for the four sides of the box `(x0, y0, x1, y1)` of every token, whole numbers from 0
    to 1000, and for its height and width. Both x share a table, and so do both y.
    """
    let x = Embedding(; num=1024, dim)
    let y = Embedding(; num=1024, dim)
    left = x(boxes[:, :, 0])
    top = y(boxes[:, :, 1])
    right = x(boxes[:, :, 2])
    bottom = y(boxes[:, :, 3])
    height = Embedding(min(max(boxes[:, :, 3] - boxes[:, :, 1], 0), 1023); num=1024, dim=extent)
    width = Embedding(min(max(boxes[:, :, 2] - boxes[:, :, 0], 0), 1023); num=1024, dim=extent)
}

layer EncoderLayer(x: [N, L, D], bias: [N, H, L, L]; heads: int, hidden: int, eps: float) -> (y: [N, L, D]) {
    """Self-attention and a feed-forward network, each normalized after its residual, as in BERT."""
    x = LayerNorm(x + MultiHeadAttention(x; mask=bias, heads); eps)
    y = LayerNorm(x + MLP(x; hidden); eps)
}

layer HidePadding(@dtype(:int64) mask: [N, L]) -> (bias: [N, 1, L, L]) {
    """Attention bias that hides the tokens with `mask` 0."""
    bias = Expand(Where(Unsqueeze(Unsqueeze(mask, axis=1), axis=1) .== 0, -inf, 0.0), [N, 1, L, L])
}

layer SpatialBias(@dtype(:int64) places: [N, L]; heads: int, buckets: int, max_distance: int) -> (y: [N, heads, L, L]) {
    """One learned number per head and bucket of the distance between two tokens."""
    param table: [buckets, heads]
    distance = Unsqueeze(places, axis=1) .- Unsqueeze(places, axis=2)
    y = Rearrange(Gather(table, RelativePositionBuckets(distance; buckets, max_distance)), [N, Q, K, heads],
                  [N, heads, Q, K])
}

model LayoutLM(@dtype(:int64) ids: [N, T], @dtype(:int64) boxes: [N, T, 4], @dtype(:int64) mask: [N, T];
               vocab: int = 30522, dim: int = 768, layers: int = 12, heads: int = 12, hidden: int = 3072,
               positions: int = 512, classes: int = 7) -> (logits: [N, T, classes]) {
    """
    The first LayoutLM, base size without images, labels the tokens of a form: BERT, to whose
    embeddings those of the boxes are added.
    """
    (left, top, right, bottom, height, width) = BoxEmbedding(boxes; dim)
    x = Embedding(ids; num=vocab, dim) .+ Embedding(arange(T); num=positions, dim)
    # all tokens belong to the first of the two segments of BERT
    x = x + left + top + right + bottom + height + width .+ Embedding(arange(1); num=2, dim)
    x = LayerNorm(x, eps=1e-12)
    bias = HidePadding(mask)
    for i in 0:layers {
        x = EncoderLayer(x, bias; heads, hidden, eps=1e-12)
    }
    logits = Linear(x, out=classes)
}

model LayoutLMv3(@dtype(:int64) ids: [N, T], @dtype(:int64) boxes: [N, T, 4], @dtype(:int64) mask: [N, T],
                 img: [N, 3, 224, 224]; vocab: int = 50265, dim: int = 768, layers: int = 12, heads: int = 12,
                 hidden: int = 3072, positions: int = 512, patch: int = 16, coordinate: int = 128, extent: int = 128,
                 classes: int = 7, pad: int = 1) -> (logits: [N, T, classes]) {
    """
    LayoutLMv3-base labels the tokens of a form: the tokens with their boxes and the patches of
    the page run through one encoder. Padding is on the right, with `mask` 0.
    """
    let S = 224 / patch
    let P = S * S + 1
    group "Text" {
        (left, top, right, bottom, height, width) = BoxEmbedding(boxes, dim=coordinate; extent)
        # positions count from `pad + 1`, as in RoBERTa; padding has the number `pad`
        known = Where(ids .== pad, 0, 1)
        places = CumSum(known, axis=1) .* known + pad
        text = Embedding(ids; num=vocab, dim) + Embedding(places; num=positions + pad + 1, dim)
        text = text .+ Embedding(arange(1); num=1, dim) + Concat(left, top, right, bottom, height, width, axis=2)
        text = LayerNorm(text)
    }
    group "Image" {
        param class_token: [1, dim]
        param table: [P, dim]
        image = Concat(Expand(class_token, [N, 1, dim]), PatchEmbed(img; dim, patch), axis=1) .+ table
        image = LayerNorm(image, eps=1e-6)
    }
    group "Distances" {
        # the class token has the box (1, 1, 999, 999), the patches those of a grid
        edges = FloorDiv(1000 * arange(S + 1), S)
        x0 = Rearrange(Expand(edges[0:S], [S, S]), [h, w], [(h, w)])
        y1 = Rearrange(Expand(edges[1:S + 1], [S, S]), [w, h], [(h, w)])
        x0 = Expand(Concat(arange(2, start=1), x0, axis=0), [N, P])
        y1 = Expand(Concat(arange(1000, start=999), y1, axis=0), [N, P])
        order = Concat(Expand(arange(T), [N, T]), Expand(arange(P), [N, P]), axis=1)
        bias = SpatialBias(order; heads, buckets=32, max_distance=128)
        bias = bias + SpatialBias(Concat(boxes[:, :, 0], x0, axis=1); heads, buckets=64, max_distance=256)
        bias = bias + SpatialBias(Concat(boxes[:, :, 3], y1, axis=1); heads, buckets=64, max_distance=256)
    }
    bias = bias * (1 / sqrt(dim / heads)) .+ HidePadding(Concat(mask, Expand(arange(2, start=1), [N, P]), axis=1))
    x = LayerNorm(Concat(text, image, axis=1))
    for i in 0:layers {
        x = EncoderLayer(x, bias; heads, hidden, eps=1e-5)
    }
    logits = Linear(x[:, 0:T], out=classes)
}
```

- **Fidelity:** faithful: `LayoutLMv3` is the released base model fine-tuned for FUNSD, `LayoutLM`
  the first version without image features, with the same kind of labels. The seven labels are the
  begin and the inside of headers, questions and answers, and "other". LayoutLMv3 large has
  `dim=1024, layers=24, heads=16, hidden=4096, coordinate=171, extent=170`. Left out: OCR,
  tokenizer, scaling of the image, the heads of the pre-training, and LayoutLMv2, whose CNN is a
  model of its own.
- **Checked:** with weights fine-tuned on FUNSD against `LayoutLMv3ForTokenClassification` and
  `LayoutLMForTokenClassification` of `transformers`, on all 50 test pages in batches with padding.
  The scores agree within 0.0002 (LayoutLMv3) and 0.0003 (LayoutLM), and all labels are equal.
  LayoutLMv3 with the weights of the authors reaches an F1 of 90.6, as they state; LayoutLM reaches
  78.4 with weights trained by others (78.7 stated), here with a box for every word.
- **Details of the code:** positions of the text start at 2, as in RoBERTa, but at 0 for the bias;
  the image is normalized with an `eps` of 1e-6, everything else of LayoutLMv3 with 1e-5 and
  LayoutLM with 1e-12.
- **Parameters:** 125,332,359 (`LayoutLMv3`) and 112,042,759 (`LayoutLM`), each with 5,383 of the
  labels. The paper states 133M for LayoutLMv3 base, but the released file has 125,326,976 without
  labels. The file of LayoutLM has 590,592 more in a pooling layer that labels do not use.
- **Std ops:** `Embedding`, `min`, `max`, `LayerNorm`, `MultiHeadAttention`, `MLP`, `Expand`,
  `Where`, `Unsqueeze`, `Rearrange`, `Gather`, `RelativePositionBuckets`, `arange`, `Linear`,
  `CumSum`, `Concat`, `PatchEmbed`, `FloorDiv`, `sqrt`.
- **Local layers:** `BoxEmbedding`, `EncoderLayer`, `HidePadding` and `SpatialBias`.
- **ONNX:** exports with `sinnd-onnx`, 379 nodes for `LayoutLMv3` and 280 for `LayoutLM`.

## References

- **Paper:** Yiheng Xu, Minghao Li, Lei Cui, Shaohan Huang, Furu Wei, Ming Zhou, "LayoutLM:
  Pre-training of Text and Layout for Document Image Understanding", KDD 2020.
  <https://arxiv.org/abs/1912.13318>
- **Paper (LayoutLMv2):** Yang Xu, Yiheng Xu, Tengchao Lv, Lei Cui, Furu Wei, et al., "LayoutLMv2:
  Multi-modal Pre-training for Visually-Rich Document Understanding", ACL 2021.
  <https://arxiv.org/abs/2012.14740>
- **Paper (LayoutLMv3):** Yupan Huang, Tengchao Lv, Lei Cui, Yutong Lu, Furu Wei, "LayoutLMv3:
  Pre-training for Document AI with Unified Text and Image Masking", ACM Multimedia 2022.
  <https://arxiv.org/abs/2204.08387>
- **Code:** <https://github.com/microsoft/unilm>, folders `layoutlm`, `layoutlmv2` and `layoutlmv3`
- **Reference implementation:** `transformers` `LayoutLMv3ForTokenClassification` with the weights
  at <https://huggingface.co/HYPJUDY/layoutlmv3-base-finetuned-funsd>,
  `LayoutLMForTokenClassification` with those at <https://huggingface.co/philschmid/layoutlm-funsd>
- **Further reading:** Yiheng Xu et al., "LayoutXLM: Multimodal Pre-training for Multilingual
  Visually-rich Document Understanding", 2021, <https://arxiv.org/abs/2104.08836>
