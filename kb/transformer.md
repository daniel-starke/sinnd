---
name: Transformer
aliases: [Vanilla Transformer, Original Transformer]
authors: [Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, et al.]
organization: [Google Brain, Google Research, University of Toronto]
published: 2017-06-12
venue: NeurIPS 2017
field: language
fields: [sequence, speech, multimodal, vision/classification]
tags: [transformer, self-attention, multi-head-attention, encoder-decoder, positional-encoding, layer-normalization, nmt, sequence-to-sequence, bpe]
parameters:
  Base: 63.0M
  Big: 214.2M
license: Apache-2.0
sinnd: faithful
---

# Transformer

The sequence-to-sequence model built only from attention and position-wise feed-forward layers: no
recurrence and no convolution, so every position of a sequence trains in parallel. It beat the best
recurrent and convolutional translation systems with a fraction of their training compute and became
the basis of most large models since.

## Purpose and applications

The paper's task is machine translation: an encoder reads a source sentence into a sequence of
vectors, a decoder writes the translation one token at a time, and the two communicate through
attention. Recurrent networks have to process a sentence token by token, which prevents parallel
computation within a sentence; in convolutional models the number of operations between two
positions grows with their distance. The Transformer connects every pair of positions in one step.
The paper also applies it to English constituency parsing. The same blocks, often with the
normalization moved and other position encodings, then became the usual architecture of language
models ([BERT](bert.md), [GPT](gpt.md), [T5](t5.md)) and spread to speech
([Conformer](conformer.md), [Whisper](whisper.md)), vision ([ViT](vision-transformer.md)), protein
structure ([AlphaFold 2](alphafold-2.md)) and multimodal models.

## Key innovations

- **Self-attention as the only mixing operation**: tokens exchange information by attending to each
  other, so any two positions are one operation apart and all positions are computed in parallel
  (Table 1).
- **Scaled dot-product attention**: `softmax(Q K' / √dk) V`. For large `dk` the dot products grow
  and push the softmax into regions with very small gradients; the factor `1 / √dk` counteracts that
  (§3.2.1).
- **Multi-head attention**: `h` parallel attention functions over projections of width
  `dk = dv = dmodel / h` look at different subspaces; their outputs are concatenated and projected.
  The cost is about that of one head of full width (§3.2.2).
- **Sinusoidal positional encodings**: sines and cosines of geometrically spaced wavelengths tell
  the model the order of the tokens. They need no parameters, and the authors hoped that they carry
  over to longer sentences than those of the training (§3.5).

## Architecture

Source and target tokens are looked up in one embedding matrix, which is also the output layer
before the softmax; the embeddings are multiplied by `√dmodel` and the sinusoidal encoding is added.
The encoder is a stack of `N` identical layers of multi-head self-attention and a position-wise
feed-forward network (`dff = 4 dmodel`, ReLU). Each sub-layer is wrapped as
`LayerNorm(x + Sublayer(x))`. A decoder layer has a third sub-layer in the middle, which attends to
the output of the encoder, and its self-attention is masked so that a position sees only itself and
earlier ones. The decoder input is the target shifted by one position, with a zero vector in the
first place, so the output at position `t` predicts token `t` from the tokens before it. Reference
variant: the base model, `N = 6`, `dmodel = 512`, `h = 8`, `dk = dv = 64`, `dff = 2048`.

| Stage | Operation | Output shape |
|---|---|---|
| Input | source and target token ids | `[N, T]`, `[N, L]` |
| Embedding | shared table times `√512`, plus sinusoidal positions; target shifted by one | `[N, T, 512]`, `[N, L, 512]` |
| Encoder | 6 layers: self-attention (8 heads), feed-forward network (2048) | `[N, T, 512]` |
| Decoder | 6 layers: causal self-attention, attention over the encoder output, feed-forward network | `[N, L, 512]` |
| Output | product with the transposed embedding table, softmax | `[N, L, 37000]` |
| Translation | beam search with 4 hypotheses and length penalty | `[N, T + 50]` |

## Features

- Token sequences of any length: nothing in the model depends on the length, but cost and memory of
  the attention grow with its square.
- Training computes all positions at once; generation goes token by token and can store the keys and
  values of earlier positions.
- Sub-word units shared by both languages, one embedding table for source, target and output.
- The attention weights can be inspected; the paper shows heads that follow anaphora and sentence
  structure (its figures 3 to 5).
- The Tensor2Tensor code is public. Released weights of this architecture come from other groups,
  for example the OPUS-MT models of the University of Helsinki for many language pairs (biases in
  the attention, SiLU instead of ReLU) and the models of `fairseq`.

## Compute and data

- **Training data:** WMT 2014 English-German, about 4.5M sentence pairs with a shared byte-pair
  vocabulary of about 37,000 tokens, and WMT 2014 English-French, 36M sentences with a vocabulary of
  32,000 word pieces; batches of about 25,000 source and 25,000 target tokens (§5.1).
- **Training cost:** 8 NVIDIA P100: 100,000 steps in 12 hours for the base model, 300,000 steps in
  3.5 days for the big one, estimated as 3.3 · 10^18 and 2.3 · 10^19 FLOPs. Adam with `β1 = 0.9`,
  `β2 = 0.98`, `ε = 10^-9`, a linear warm-up of 4,000 steps followed by decay with the inverse
  square root of the step, label smoothing 0.1, dropout 0.1 (big model for English-German 0.3).
- **Results:** BLEU on newstest2014 (Table 2): English-German 27.3 (base) and 28.4 (big) against
  26.36 of the best earlier ensemble, English-French 38.1 and 41.8 against 41.29. With 4 layers it
  reaches an F1 of 91.3 in constituency parsing on section 23 of the Wall Street Journal corpus from
  its 40,000 training sentences, 92.7 with additional data (Table 4).

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Big model | 2017 | Width 1024, 16 heads, feed-forward width 4096; 213M parameters, 28.4 BLEU | — |
| Learned positions | 2017 | Learned position embeddings instead of sinusoids; nearly identical (Table 3, row E) | — |
| Pre-LN Transformer | 2017 | `x + Sublayer(LayerNorm(x))` and a final normalization; later default of Tensor2Tensor, analyzed by Xiong et al. (2020): trains without warm-up | — |
| Relative positions | 2018 | Shaw et al.: learned vectors of the distance in the attention; +1.3 BLEU on English-German, +0.3 on English-French | — |
| Scaling NMT | 2018 | Ott et al.: the big model with large batches and half precision; 29.3 BLEU after 85 minutes on 128 GPUs | — |
| Universal Transformer | 2018 | One layer applied repeatedly, with a step embedding and optional halting | [Universal Transformer](universal-transformer.md) |
| BERT | 2018 | Encoder only, pre-trained by filling in masked words | [BERT](bert.md) |
| GPT | 2018 | Decoder only, trained as a language model | [GPT](gpt.md) |
| Transformer-XL | 2019 | Memory of the previous segment and relative positions for long texts | [Transformer-XL](transformer-xl.md) |
| T5 | 2019 | Encoder-decoder with relative position biases, pre-trained by span corruption | [T5](t5.md) |
| Vision Transformer | 2020 | Encoder over image patches, pre-LN, class token | [Vision Transformer](vision-transformer.md) |

## Lineage

- **Predecessors:** [sequence to sequence](seq2seq.md) learning and
  [Bahdanau attention](bahdanau-attention.md) (encoder and decoder with attention), [GNMT](gnmt.md)
  (word pieces, length penalty), [ByteNet](bytenet.md) and [ConvS2S](convs2s.md) (parallel
  convolutional models), [end-to-end memory networks](memory-network.md) (repeated attention steps),
  residual connections ([ResNet](resnet.md)) and layer normalization.
- **Successors:** [BERT](bert.md), [GPT](gpt.md), [T5](t5.md), [Transformer-XL](transformer-xl.md),
  [Universal Transformer](universal-transformer.md), [Vision Transformer](vision-transformer.md),
  [Conformer](conformer.md), [LLaMA](llama.md) and the other language models.

## Strengths and weaknesses

### Strengths

- Training is parallel over all positions: better translations than the [GNMT](gnmt.md) ensemble
  with a fiftieth (base) or an eighth (big) of its estimated training cost on English-German.
- Any two positions are one attention step apart, whatever their distance.
- Simple, uniform blocks that carry over to images, audio and graphs with little change.
- No recurrent state: the same code serves as encoder, decoder and language model.

### Weaknesses

- Time and memory grow with the square of the length; long inputs need sparse, linear or state-space
  variants ([Longformer](longformer.md), [Linear Transformer](linear-transformer.md),
  [Mamba](mamba.md)).
- Absolute positions are weaker than relative ones: Shaw et al. gain 1.3 BLEU on English-German.
- The normalization after the residual sum needs a learning rate warm-up; most later models
  normalize before each sub-layer.
- Generation is sequential, one decoder pass per token.

## SiNND

```sinnd
import std.nn

layer EncoderLayer(x: [N, T, D]; heads: int, hidden: int) -> (y: [N, T, D]) {
    """Self-attention and a feed-forward network, each as `LayerNorm(x + Sublayer(x))` (paper §3.1)."""
    x = LayerNorm(x + MultiHeadAttention(x; heads, use_bias=false), eps=1e-6)
    y = LayerNorm(x + MLP(x; hidden, act=ReLU), eps=1e-6)
}

layer DecoderLayer(x: [N, L, D], memory: [N, T, D]; heads: int, hidden: int) -> (y: [N, L, D]) {
    """Causal self-attention, attention over the encoder output and the feed-forward network."""
    x = LayerNorm(x + MultiHeadAttention(x; heads, causal=true, use_bias=false), eps=1e-6)
    x = LayerNorm(x + MultiHeadAttention(x, memory; heads, use_bias=false), eps=1e-6)
    y = LayerNorm(x + MLP(x; hidden, act=ReLU), eps=1e-6)
}

layer Encoder(words: [N, T, D]; depth: int, heads: int, hidden: int) -> (memory: [N, T, D]) {
    """Adds the sinusoidal positions (paper §3.5) and applies the encoder layers."""
    x = words .+ SinusoidalPositions(arange(T), dim=D)
    for i in 0:depth {
        x = EncoderLayer(x; heads, hidden)
    }
    memory = x
}

layer Decoder(words: [N, L, D], memory: [N, T, D]; depth: int, heads: int, hidden: int)
    -> (y: [N, L, D]) {
    """`y[:, t]` predicts word `t` from the words before it: the input is shifted by a zero vector."""
    shifted = Concat(zeros([N, 1, D]), words[:, 0:L - 1]; axis=1)
    y = shifted .+ SinusoidalPositions(arange(L), dim=D)
    for i in 0:depth {
        y = DecoderLayer(y, memory; heads, hidden)
    }
}

model Transformer(@dtype(:int64) source: [N, T], @dtype(:int64) target: [N, L];
                  vocab: int = 37000, dim: int = 512, depth: int = 6, heads: int = 8,
                  hidden: int = 2048) -> (prob: [N, L, vocab]) {
    """
    The base model for English to German: `prob[:, t]` is the distribution of `target[:, t]` given
    the source and the target words before it. One matrix serves as both embeddings and as the
    output layer (paper §3.4).
    """
    param embedding: [vocab, dim]
    let scale = sqrt(dim)
    memory = Encoder(Gather(embedding, source) * scale; depth, heads, hidden)
    y = Decoder(Gather(embedding, target) * scale, memory; depth, heads, hidden)
    prob = Softmax(y * embedding')
}

model TransformerTranslate(@dtype(:int64) source: [N, T]; vocab: int = 37000, dim: int = 512,
                           depth: int = 6, heads: int = 8, hidden: int = 2048, beam: int = 4,
                           alpha: float = 0.6, extra: int = 50, pad: int = 0, eos: int = 1)
    -> (translation: [N, T + extra], score: [N]) {
    """
    Beam search with length penalty (paper §6.1): of the 2 `beam` best continuations, the best
    `beam` open ones go on and those that end with <eos> compete for the best translation, at most
    `extra` words longer than the source. `score` is `log P / ((5 + length) / 6)^alpha`.
    """
    param embedding: [vocab, dim]
    let limit = T + extra
    let scale = sqrt(dim)
    let decoder = Decoder(; depth, heads, hidden)
    memory = Encoder(Gather(embedding, source) * scale; depth, heads, hidden)
    memory = Gather(memory, FloorDiv(arange(N * beam), beam))
    empty = arange(pad + 1, start=pad)
    words = Expand(empty, [N * beam, limit])
    translation = Expand(empty, [N, limit])
    score = full([N], -inf)
    # the hypotheses are equal at the start: only one of them may be extended
    log_probs = Expand(Where(Unsqueeze(arange(beam), axis=0) .== 0, 0.0, -inf), [N, beam])
    step = arange(1)
    length = ones([1])
    # an open translation can at best keep its log probability and reach the longest length
    while Any(log_probs[:, 0] / ((5 + limit) / 6)^alpha .>= score), max=limit {
        # the causal decoder reads the whole prefix again instead of keeping its keys and values
        y = Gather(decoder(Gather(embedding, words) * scale, memory), step[0]; axis=1)
        next = Rearrange(LogSoftmax(y * embedding'), [(N, beam), V], [N, beam, V])
        total = Rearrange(Unsqueeze(log_probs, axis=2) .+ next, [N, B, V], [N, (B, V)])
        (best, index) = TopK(total, k=2beam)
        word = Mod(index, vocab)
        row = FloorDiv(index, vocab) .+ Unsqueeze(arange(N) * beam, axis=1)
        grown = Where(arange(limit) .== step, Unsqueeze(word, axis=2), Gather(words, row))
        # the best translation that ends in this step against the best one so far
        ends = word .== eos
        (top, at) = TopK(Where(ends, best, -inf) ./ ((5 + length) / 6).^alpha, k=1)
        better = top .> Unsqueeze(score, axis=1)
        candidate = Gather(Reshape(grown, [N * 2beam, limit]), arange(N) * 2beam + at[:, 0])
        translation = Where(better, candidate, translation)
        score = max(score, top[:, 0])
        # the best open continuations
        (log_probs, open) = TopK(Where(ends, -inf, best), k=beam)
        kept = Reshape(open .+ Unsqueeze(arange(N) * 2beam, axis=1), [N * beam])
        words = Gather(Reshape(grown, [N * 2beam, limit]), kept)
        step = step + 1
        length = length + 1
    }
    # nothing ended within the limit: the most likely open continuation
    none = score .== -inf
    translation = Where(Unsqueeze(none, axis=1), Gather(words, arange(N) * beam), translation)
    score = Where(none, log_probs[:, 0], score)
}
```

- **Fidelity:** faithful: the base model of Table 3 and the beam search of §6.1 (beam 4, `alpha`
  0.6, at most 50 tokens more than the source). 63,045,632 parameters with 37,000 tokens; the
  paper's table gives 65M. `dim=1024, heads=16, hidden=4096` gives the big model with 214,171,648
  (table: 213M). The attention has no biases, as in the paper's formulas and in later Tensor2Tensor
  versions; the version published with the paper has them. The start vector of zeros, `eps` 1e-6 and
  the search are those of Tensor2Tensor, whose sinusoids have slightly other wavelengths and are not
  interleaved. The search reads the whole prefix again in every step instead of keeping keys and
  values, which gives the same result. Left out: dropout, padding masks, label smoothing and the
  average of the last checkpoints.
- **Std ops:** `LayerNorm`, `MultiHeadAttention`, `MLP`, `ReLU`, `SinusoidalPositions`, `arange`,
  `Concat`, `zeros`, `Gather`, `Softmax`, `FloorDiv`, `Expand`, `full`, `Where`, `Unsqueeze`,
  `ones`, `Any`, `Rearrange`, `LogSoftmax`, `TopK`, `Mod`, `Reshape`, `max`.
- **Local layers:** `EncoderLayer`, `DecoderLayer`, `Encoder`, `Decoder`.
- **ONNX:** both models export with `sinnd-onnx` (264 and 165 nodes; the search is a `Loop`). With
  random weights at a small size the probabilities agree with a PyTorch transcription of
  Tensor2Tensor within 3e-7, and the search returns the same translations for beams 1, 3, 4 and 5
  and three length penalties (150 sentences). With the released English-German model of OPUS-MT, for
  which the block gets biases, SiLU and sines before cosines, three sentences are translated as by a
  list-based beam search over the implementation in `transformers` (*"Why is it rare to discover new
  marine mammal species?"* becomes *"Warum ist es selten, neue Meeressäugerarten zu entdecken?"*),
  with probabilities equal within 3e-6.

## References

- **Paper:** Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N.
  Gomez, Łukasz Kaiser, Illia Polosukhin, "Attention Is All You Need", NeurIPS 2017.
  <https://arxiv.org/abs/1706.03762>
- **Code:** Tensor2Tensor, `tensor2tensor/models/transformer.py`
  <https://github.com/tensorflow/tensor2tensor>
- **Reference implementation:** Marian models in Hugging Face `transformers`, with the weights of
  OPUS-MT <https://huggingface.co/Helsinki-NLP/opus-mt-en-de>; "The Annotated Transformer"
  <https://github.com/harvardnlp/annotated-transformer>
- **Further reading:** Ruibin Xiong et al., "On Layer Normalization in the Transformer
  Architecture", ICML 2020 <https://arxiv.org/abs/2002.04745>; Peter Shaw, Jakob Uszkoreit, Ashish
  Vaswani, "Self-Attention with Relative Position Representations", NAACL 2018
  <https://arxiv.org/abs/1803.02155>; Myle Ott, Sergey Edunov, David Grangier, Michael Auli,
  "Scaling Neural Machine Translation", WMT 2018 <https://arxiv.org/abs/1806.00187>
