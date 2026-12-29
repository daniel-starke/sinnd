---
name: TrOCR
aliases: [Transformer-based OCR, TrOCR-Small, TrOCR-Base, TrOCR-Large]
authors: [Minghao Li, Tengchao Lv, Jingye Chen, Lei Cui, Yijuan Lu, et al.]
organization: [Microsoft, Beihang University]
published: 2021-09-21
venue: AAAI 2023
field: vision/classification
fields: [language, multimodal]
tags: [transformer, encoder-decoder, vit, deit, beit, text-recognition, ocr, pre-training, autoregressive]
parameters:
  TrOCR-Small: 62M
  TrOCR-Base: 334M
  TrOCR-Large: 558M
compute:
  TrOCR-Small: 12.4 GMACs @ 384² (encoder) + 1.2 GMACs per 20-token decoder pass
license: MIT (microsoft/unilm)
sinnd: faithful
---

# TrOCR

An end-to-end text recognizer built only from transformers: a pre-trained image transformer
(DeiT or BEiT) encodes the text line image as patches and a pre-trained text transformer decoder
generates its word pieces autoregressively. Without CNNs, CTC or language-model post-processing it
outperformed earlier recognizers on printed, handwritten and scene text.

## Purpose and applications

Built to bring large-scale pre-training of both vision and language models to optical character
recognition, which had relied on CNN feature extractors, RNN sequence models and CTC
(CRNN-style). Used for recognizing cropped text lines in receipts and documents (printed),
handwriting (IAM) and scene text, typically after a text line detector; the Hugging Face models are
common building blocks of OCR and document understanding pipelines.

## Key innovations

- **Pre-trained image and text transformers as encoder and decoder**: the encoder is initialized
  from DeiT or BEiT, the decoder from RoBERTa (the last half of its layers) or MiniLM, with
  cross-attention added; no convolutional backbone.
- **Word-piece generation**: the decoder predicts BPE or SentencePiece word pieces
  autoregressively, so the output vocabulary and an implicit language model come with the decoder.
- **Two-stage pre-training on synthetic and collected text lines**: 684M printed text lines from
  two million PDF pages, then task-specific sets (17.9M synthetic handwritten lines, 3.3M printed
  receipt lines, MJSynth and SynthText for scene text) before fine-tuning.

## Architecture

Reference variant: TrOCR-Small fine-tuned on SROIE receipts (`microsoft/trocr-small-printed`). The
text line image is resized to 384x384 and normalized to [-1, 1]. A DeiT-Small encoder cuts it into
16x16 patches (576 tokens), adds the class and distillation tokens and learned positions and runs 12
pre-norm layers (384 wide, 6 heads). The decoder (6 post-norm layers, 256 wide, 8 heads, ReLU FFN of
1024, initialized from MiniLM) embeds the word pieces scaled by √256 plus learned positions, normalizes
them, and attends causally to the generated prefix and through cross-attention to all 578 encoder
tokens; a linear layer predicts the next of 64,044 word pieces. Decoding starts from `</s>` (id 2)
and stops at `</s>`; the paper uses beam search with 10 beams, the Hugging Face default is greedy.

| Stage | Operation | Output shape |
|---|---|---|
| Input | Text line image resized to 384x384, normalized | `[N, 3, 384, 384]` |
| Patch embedding | Conv 16x16 stride 16, class and distillation tokens, positions | `[N, 578, 384]` |
| Encoder | 12 pre-norm transformer layers, final LayerNorm | `[N, 578, 384]` |
| Decoder step | Embedding + positions, 6 post-norm layers with cross-attention | `[N, L, 256]` |
| Output | Linear to word pieces, next token by arg max | `[N, L, 64044]` |
| Generation | Repeat until `</s>` or the length limit | `[N, _]` |

## Features

- Input: one cropped text line (any aspect ratio, stretched to 384x384); output: a word-piece
  sequence, detokenized to text.
- Released fine-tuned models: Small, Base and Large for printed text (SROIE) and handwriting (IAM),
  stage-1 pre-trained checkpoints and scene-text models (fairseq and Hugging Face transformers).
- Base and Large use BEiT encoders and RoBERTa-Large decoders with the GPT-2 BPE vocabulary; Small
  uses DeiT and MiniLM with a SentencePiece vocabulary.

## Compute and data

- **Training data:** first stage 684M printed text lines from two million PDF pages; second stage
  17.9M synthetic handwritten lines (5,427 fonts, including IIIT-HWS), 3.3M printed receipt lines
  (about 53K real receipts and 1M synthetic lines), MJSynth and SynthText for scene text;
  fine-tuning on SROIE, IAM and the scene text benchmarks.
- **Training cost:** 32 V100 GPUs (32 GB) for pre-training and 8 for fine-tuning, batch size 2,048,
  learning rate 5e-5.
- **Results:** SROIE F1: Small 95.82, Base 96.34, Large 96.58; IAM CER: Small 4.22, Base 3.42,
  Large 2.89 (synthetic + IAM data); inference on IAM: Small 8.37, Base 4.60 sentences per second.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| TrOCR-Base | 2021 | BEiT-Base encoder (768 wide, no query/key/value biases in the Hugging Face model), RoBERTa-Large decoder (12 layers, 1024 wide, 16 heads, GELU), GPT-2 BPE vocabulary of 50,265 | — |
| TrOCR-Large | 2021 | BEiT-Large encoder (24 layers, 1024 wide), RoBERTa-Large decoder | — |
| TrOCR handwritten | 2021 | Same models fine-tuned on IAM after synthetic handwriting pre-training | — |
| [CRNN](crnn.md) | 2015 | CNN features, bidirectional LSTMs and CTC instead of a transformer encoder-decoder | [CRNN](crnn.md) |
| [Donut](donut.md) | 2021 | Swin encoder and BART decoder reading whole documents into structured output without OCR | [Donut](donut.md) |

## Lineage

- **Predecessors:** [CRNN](crnn.md) and attention-based recognizers,
  [Transformer](transformer.md), [Vision Transformer](vision-transformer.md), [DeiT](deit.md),
  [BEiT](beit.md), [BERT](bert.md)-family decoders (RoBERTa, MiniLM).
- **Successors:** OCR-free document models such as [Donut](donut.md).

## Strengths and weaknesses

### Strengths

- Simple, convolution-free architecture that reuses off-the-shelf pre-trained models; strong on
  printed, handwritten and scene text without an external language model.
- Word-piece output handles any character set of the tokenizer and learns spelling context.

### Weaknesses

- Large and slow compared with CRNN (62M to 558M parameters, autoregressive decoding with beam
  search); one text line at a time, needs a separate detector.
- Stretching every line to 384x384 distorts long lines; the decoder can hallucinate plausible text
  for illegible input.

## SiNND

```sinnd
import std.nn

layer Attention(x: [N, T, D], context: [N, S, C], mask = nothing; heads: int) -> (y: [N, T, D]) {
    """Multi-head attention of `x` over `context` with separate query, key and value projections."""
    let d = D / heads
    q = Rearrange(Linear(x, out=D), [N, T, (heads, d)], [N, heads, T, d])
    k = Rearrange(Linear(context, out=D), [N, S, (heads, d)], [N, heads, S, d])
    v = Rearrange(Linear(context, out=D), [N, S, (heads, d)], [N, heads, S, d])
    scores = q * (1 / sqrt(d)) * k'                                    # [N, heads, T, S]
    if !isnothing(mask) {
        scores = scores .+ mask
    }
    y = Linear(Rearrange(Softmax(scores) * v, [N, heads, T, d], [N, T, (heads, d)]), out=D)
}

layer EncoderLayer(x: [N, S, D]; heads: int) -> (y: [N, S, D]) {
    """Pre-norm ViT layer of the DeiT encoder (LayerNorm eps 1e-12)."""
    h = LayerNorm(x, eps=1e-12)
    x = x + Attention(h, h; heads)
    y = x + MLP(LayerNorm(x, eps=1e-12), hidden=4D)
}

layer DecoderLayer(x: [N, L, D], memory: [N, S, C], causal: [L, L]; heads: int, ffn: int)
    -> (y: [N, L, D]) {
    """Post-norm transformer decoder layer: masked self-attention, cross-attention, ReLU FFN."""
    x = LayerNorm(x + Attention(x, x, causal; heads))
    x = LayerNorm(x + Attention(x, memory; heads))
    y = LayerNorm(x + Linear(ReLU(Linear(x, out=ffn)), out=D))
}

layer TextDecoder(@dtype(:int64) ids: [N, L], memory: [N, S, C]; vocab: int, dim: int,
                  depth: int, heads: int, ffn: int, positions: int = 512)
    -> (logits: [N, L, vocab]) {
    """
    The text decoder (MiniLM-initialized for TrOCR-Small): scaled token embedding plus learned
    position embedding (offset 2, as in fairseq), LayerNorm, post-norm layers, vocabulary
    projection.
    """
    param position_table: [positions + 2, dim]
    "Learned position embeddings; rows 0 and 1 are unused offsets."
    x = Embedding(ids; num=vocab, dim) * sqrt(dim) .+ position_table[2:2 + L]
    x = LayerNorm(x)
    causal = Where(LessEqual(Unsqueeze(arange(L), axis=0), Unsqueeze(arange(L), axis=1)), 0.0,
                   -1e9)                                                # [L, L]
    for i in 0:depth {
        x = DecoderLayer(x, memory, causal; heads, ffn)
    }
    logits = Linear(x, out=vocab, use_bias=false)
}

model TrOCR(img: [N, 3, 384, 384]; width: int = 384, depth: int = 12, heads: int = 6,
            vocab: int = 64044, dim: int = 256, decoder_depth: int = 6, decoder_heads: int = 8,
            ffn: int = 1024, start: int = 2, pad: int = 1, eos: int = 2, max_len: int = 20)
    -> (tokens: [N, _]) {
    """
    TrOCR-Small (printed): a DeiT encoder reads the text line image (RGB, normalized to
    [-1, 1]); the text decoder generates word pieces greedily until every sequence produced the
    end token `eos` or `max_len - 1` tokens are generated.
    """
    group "Encoder" {
        param cls_token: [1, 1, width]
        param distillation_token: [1, 1, width]
        param position_embedding: [1, 2 + 24 * 24, width]
        patches = Rearrange(Conv(img, out=width, kernel=16, stride=16), [N, width, Hp, Wp],
                            [N, (Hp, Wp), width])                       # [N, 576, 384]
        x = Concat(Expand(cls_token, [N, 1, width]), Expand(distillation_token, [N, 1, width]),
                   patches, axis=1) + position_embedding
        for i in 0:depth {
            x = EncoderLayer(x; heads)
        }
        memory = LayerNorm(x, eps=1e-12)                                # [N, 578, 384]
    }
    let decoder = TextDecoder(; vocab, dim, depth=decoder_depth, heads=decoder_heads, ffn)
    # fixed-size token buffer: position 0 holds the start token, generated tokens fill the rest;
    # the causal mask hides the padding behind the current position
    ids = Expand(Where(Equal(Unsqueeze(arange(max_len), axis=0), 0), start, pad), [N, max_len])
    step = arange(1)
    done = full([N], false)
    tokens = while !All(done), max=max_len - 1, axis=1 {
        logits = decoder(ids, memory)                                   # [N, max_len, vocab]
        next = ArgMax(Gather(logits, step, axis=1)[:, 0], axis=-1)      # [N]
        ids = Where(Equal(Unsqueeze(arange(max_len), axis=0), step + 1), Unsqueeze(next, axis=1),
                    ids)
        done = done .| (next .== eos)
        step = step + 1
        yield next
    }
}
```

- **Fidelity:** faithful: `VisionEncoderDecoderModel` of `microsoft/trocr-small-printed` with
  greedy decoding (`num_beams=1`, as the Hugging Face default); 61,448,832 parameters, equal to the
  checkpoint (the unused DeiT pooler is not part of it). With the released weights the export
  generates the same token ids as `generate(max_length=20)` for rendered printed lines. The
  decoder runs inside a `while` loop on a fixed buffer of `max_len` tokens (start token, generated
  tokens, padding): the causal mask hides the padding, so every step recomputes the whole prefix
  instead of caching keys and values. Finished sequences keep producing tokens until all are done
  (Hugging Face pads them). Beam search, resizing and tokenization stay outside the block.
- **Std ops:** `Conv`, `LayerNorm`, `Linear`, `MLP` (GELU), `ReLU`, `Softmax`, `Embedding`,
  `Gather`, `ArgMax`, `Where`, `arange`, `Expand`, `Concat`, `full`, `const`, `All`, `Rearrange`,
  `Unsqueeze`, `Equal`, `LessEqual`.
- **Local layers:** `Attention`, `EncoderLayer`, `DecoderLayer`, `TextDecoder`.
- **ONNX:** exports with `sinnd-onnx` (the generation loop becomes an ONNX `Loop`).

## References

- **Paper:** Minghao Li, Tengchao Lv, Jingye Chen, Lei Cui, Yijuan Lu, Dinei Florencio, Cha Zhang,
  Zhoujun Li, Furu Wei, "TrOCR: Transformer-based optical character recognition with pre-trained
  models", AAAI 2023, <https://arxiv.org/abs/2109.10282>
- **Code:** <https://github.com/microsoft/unilm/tree/master/trocr>
- **Reference implementation:** Hugging Face transformers `VisionEncoderDecoderModel` and
  `TrOCRForCausalLM`, <https://huggingface.co/microsoft/trocr-small-printed>
