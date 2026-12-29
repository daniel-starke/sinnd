---
name: ConvS2S
aliases: [Convolutional Sequence to Sequence Learning, Fully convolutional seq2seq]
authors: [Jonas Gehring, Michael Auli, David Grangier, Denis Yarats, Yann N. Dauphin]
organization: [Facebook AI Research]
published: 2017-05-08
venue: ICML 2017
field: language
fields: [sequence]
tags: [nmt, cnn, convolution, gated-linear-unit, attention, sequence-to-sequence, encoder-decoder, bpe]
parameters:
  WMT'14 En-Fr (15 + 15 layers): 265.7M
license: MIT (fairseq)
sinnd: faithful
---

# ConvS2S

A translation model without recurrence: convolutional blocks with gated linear units in the encoder
and the decoder, an attention module in every decoder layer, and learned position embeddings. It
beat the eight-layer [GNMT](gnmt.md) on WMT'14 English to French and English to German while
translating an order of magnitude faster.

## Purpose and applications

Recurrent encoder-decoder models compute the state of a sentence word by word, so training cannot
use the whole GPU for one sentence, and the number of non-linearities a word passes through grows
with the length of the sentence. A convolutional stack applies a fixed number of operations to each
word, its receptive field grows by `kernel - 1` per layer, and all positions are computed at once
(paper §1). The paper applies it to translation (WMT'14 and WMT'16) and to sentence summarization
(§5.7). Its code was released as the toolkit `fairseq`, which also has convolutional language models
of the same blocks. The [Transformer](transformer.md) kept the parallel computation, the attention
in every decoder layer and the position embeddings, and replaced the convolutions.

## Key innovations

- **Fully convolutional blocks with gated linear units**: each block is a 1-D convolution to twice
  the width followed by `v([A B]) = A .* sigmoid(B)` (§3.2) and a residual connection. The gated
  unit is from Dauphin et al. (2016).
- **Multi-step attention**: every decoder layer has its own attention module, so a layer can look at
  the source with the result of the layer below (§3.3). The weights compare the decoder state plus
  the embedding of the last word with the encoder outputs `z_j`, and the values are `z_j + e_j`, the
  encoder output plus the input embedding, as in key-value memory networks (Eqs. 1 and 2).
- **Scaling instead of normalization layers**: the sum of a residual block is multiplied by `√0.5`
  and the attention context by `√m` for `m` source words, and the weights are initialized for these
  scales, so the variance stays the same through the network (§3.4, §3.5).
- **Shifted states in decoding**: the decoder convolutions see only the past, and generation copies
  the unchanged activations of earlier positions instead of computing them again (§5.3).

## Architecture

Source and target sub-word units are embedded with 768-dimensional vectors, a learned vector of the
absolute position is added, and a linear layer maps them to the 512 units of the first block. The
encoder has fifteen blocks: six of 512, four of 768 and three of 1024 units with kernel 3, then one
of 2048 and one of 4096 units with kernel 1. Each block is a convolution to twice its width, a gated
linear unit and a residual sum multiplied by `√0.5`; where the width changes, a linear layer
projects the residual. A linear layer maps the top output back to 768 dimensions, the keys of the
attention; `(keys + input embedding) * √0.5` are the values.

The decoder has the same fifteen blocks with causal convolutions, which are padded by `kernel - 1`
zeros on the left only. The output `h` of each gated unit goes through the attention module of the
block: the query `(W h + b + g) * √0.5` adds the embedding `g` of the last word, a softmax over its
products with the keys weights the values, the context is multiplied by `√m`, projected and added to
`h`; then follows the residual sum of the block. Two linear layers map the top output to 512
dimensions and to the vocabulary. Reference variant: the released model for WMT'14 English to French
with vocabularies of 43,771 and 43,807 units.

| Stage | Operation | Output shape |
|---|---|---|
| Input | source unit ids with end symbol; end symbol and the target units so far | `[N, T]`, `[N, S]` |
| Embeddings | 768-dimensional unit and position vectors, summed | `[N, T, 768]`, `[N, S, 768]` |
| Encoder | 15 blocks of convolution, gated unit and residual | `[N, T, 4096]` |
| Keys, values | linear layer to 768; the values add the input embedding | `[N, T, 768]` |
| Decoder | 15 causal blocks, each with its own attention over the source | `[N, S, 4096]` |
| Output | linear to 512, linear to the vocabulary, softmax | `[N, S, 43807]` |
| Translation | beam search with 5 hypotheses | `[N, max_len]` |

## Features

- Sub-word units of a byte-pair encoding with 40K types, learned on both languages together.
- The decoder sees the last 27 target units at most (13 layers with kernel 3); the paper states 25
  for its model. The position embeddings limit a sentence to 1022 units.
- Training and scoring compute all positions at once; generation goes unit by unit.
- The attention weights averaged over the layers serve as alignment; word-based models use it to
  replace unknown words (§4.3).
- The 6003 sentences of the development set take 142 s with greedy search and 256 s with beam 5 on a
  GTX-1080ti, on a CPU with 48 threads 142 s and 482 s; [GNMT](gnmt.md) needs 3,028 s on a K80 and
  384 s on a TPU (Table 3).
- Released models for English to French and English to German in `fairseq`. They store the weight
  normalization (`weight_g`, `weight_v`), which folds into plain weights for inference.

## Compute and data

- **Training data:** WMT'14 English to French, 35.5M sentence pairs after removing sentences of more
  than 175 words and pairs with a length ratio above 1.5; WMT'14 English to German, 4.5M pairs;
  WMT'16 English to Romanian, 2.8M pairs (§4.1).
- **Training cost:** English to French: about 37 days on 8 GPUs (Nvidia M40) with 32 sentences per
  GPU; English to German: 18.5 days on one GPU. Nesterov momentum 0.99, learning rate 0.25 reduced
  by a factor of ten when the validation perplexity stops improving, gradient norm of at most 0.1
  (§4.2, §5.1).
- **Results:** BLEU on newstest2014, average of three runs: English to French 40.51 (ensemble of
  eight 41.44, of ten 41.62), English to German 25.16 (ensemble 26.43); English to Romanian 30.02 on
  newstest2016 (Tables 1 and 2). Summarization on DUC-2004: ROUGE-1 30.44, ROUGE-2 10.84, ROUGE-L
  26.90 (Table 6).

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| WMT'14 En-De model | 2017 | Ten blocks of 512 and three of 768 units with kernel 3 and two of 2048 with kernel 1 per side (in the code nine of 512, four of 1024 and two of 2048); 25.16 BLEU | — |
| WMT'16 En-Ro model | 2017 | Twenty blocks of 512 units per side; 30.02 BLEU | — |
| Summarization model | 2017 | Six blocks of 256 units per side, trained in one night on one GPU | — |
| GCNN | 2016 | The gated convolutional language model of Dauphin et al.: only the causal stack, without attention | — |
| ByteNet | 2016 | Dilated convolutions over characters without attention | [ByteNet](bytenet.md) |
| GNMT | 2016 | Recurrent: eight LSTM layers per side with one attention for the whole decoder | [GNMT](gnmt.md) |
| Transformer | 2017 | Self-attention replaces the convolutions; sinusoidal instead of learned positions | [Transformer](transformer.md) |

## Lineage

- **Predecessors:** [sequence to sequence](seq2seq.md) learning, the attention of
  [Bahdanau et al.](bahdanau-attention.md), gated linear units (Dauphin et al. 2016),
  [ByteNet](bytenet.md), [residual](resnet.md) connections, weight normalization (Salimans and
  Kingma 2016) and [end-to-end memory networks](memory-network.md) with several attention steps.
- **Successors:** the [Transformer](transformer.md), published five weeks later.

## Strengths and weaknesses

### Strengths

- Training parallelizes over all positions, and the number of non-linearities a word passes does not
  depend on the sentence length.
- Better BLEU than [GNMT](gnmt.md) on English to French (+1.6) and English to German (+0.5) in the
  same setting, with half of its GPU time for training.
- Fast generation: 9.3 times (K40) to 21.3 times (GTX-1080ti) the speed of GNMT on a K80.
- Attention in all five layers of a decoder instead of one slows training by only 4% (Table 5).

### Weaknesses

- The receptive field of the decoder is fixed: it sees the last 25 or so target words, a recurrent
  state or self-attention the whole prefix.
- Large for its time: 266M parameters, 69M of them in the embeddings and 23M in the output layer.
- No normalization layers: training depends on the scaling, the initialization and weight
  normalization fitting together.

## SiNND

```sinnd
import std.nn

layer Positions(@dtype(:int64) tokens: [N, L]; vocab: int, dim: int, positions: int)
    -> (y: [N, L, dim]) {
    """Word vectors plus learned vectors of the absolute positions (rows 0 and 1 are unused)."""
    y = Embedding(tokens; num=vocab, dim) .+ Embedding(arange(L + 2, start=2); num=positions, dim)
}

layer GatedConv(x: [N, L, C]; out: int, kernel: int, causal: bool = false) -> (y: [N, L, out]) {
    """Convolution to twice the width and a gated linear unit, `A .* sigmoid(B)` (paper §3.2)."""
    let left = ifelse(causal, kernel - 1, kernel ÷ 2)
    maps = Conv(x'; out=2out, kernel=(kernel,), pad=(left, kernel - 1 - left))
    (a, b) = Split(maps, (out, out); axis=1)
    y = (a .* sigmoid(b))'
}

layer Shortcut(x: [N, L, C]; out: int) -> (y: [N, L, out]) {
    """The input of a block, projected where the block changes the width."""
    if C == out {
        y = x
    } else {
        y = Linear(x; out)
    }
}

layer Encoder(@dtype(:int64) source: [N, T]; vocab: int, dim: int, positions: int,
              blocks: ((int, int, int)...)) -> (keys: [N, T, dim], values: [N, T, dim]) {
    """
    Residual blocks `(units, kernel, count)`; every sum of two terms is scaled by √0.5 to keep its
    variance (paper §3.4). The values of the attention add the input embeddings to its keys.
    """
    embedded = Positions(source; vocab, dim, positions)
    x = Linear(embedded; out=blocks[0][0])
    for (units, kernel, count) in blocks {
        for i in 0:count {
            x = (GatedConv(x; out=units, kernel) + Shortcut(x; out=units)) * sqrt(0.5)
        }
    }
    keys = Linear(x; out=dim)
    values = (keys + embedded) * sqrt(0.5)
}

layer Attention(h: [N, L, C], embedded: [N, L, D], keys: [N, T, D], values: [N, T, D])
    -> (y: [N, L, C], weights: [N, L, T]) {
    """
    One attention step of a decoder block (Eqs. 1, 2): the query joins the state with the
    embedding of the last word, and the context is scaled by √T.
    """
    query = (Linear(h; out=D) + embedded) * sqrt(0.5)
    weights = Softmax(query * keys')
    context = (weights * values) .* sqrt(arange(T + 1, start=T, step=1.0))
    y = (Linear(context; out=C) + h) * sqrt(0.5)
}

layer Decoder(@dtype(:int64) words: [N, L], keys: [N, T, D], values: [N, T, D]; vocab: int,
              positions: int, blocks: ((int, int, int)...))
    -> (y: [N, L, blocks[-1][0]], alignment: [N, L, T]) {
    """Causal blocks with an attention module each; `alignment` is the mean of their weights."""
    embedded = Positions(words; vocab, dim=D, positions)
    x = Linear(embedded; out=blocks[0][0])
    weights = for (units, kernel, count) in blocks {
        layer_weights = for i in 0:count {
            h = GatedConv(x; out=units, kernel, causal=true)
            (h, w) = Attention(h, embedded, keys, values)
            x = (h + Shortcut(x; out=units)) * sqrt(0.5)
            yield w
        }
        yield Sum(Stack(layer_weights...); axes=(0,))
    }
    y = x
    let counts = for block in blocks {
        yield block[2]
    }
    alignment = Sum(Stack(weights...); axes=(0,)) / sum(counts)
}

layer NextWord(x: [B..., C]; vocab: int, dim: int) -> (log_probs: [B..., vocab]) {
    """Projection to the output embedding and log probabilities of the next word."""
    log_probs = LogSoftmax(Linear(Linear(x; out=dim); out=vocab))
}

model ConvS2S(@dtype(:int64) source: [N, T], @dtype(:int64) target: [N, S];
              source_vocab: int = 43771, target_vocab: int = 43807, dim: int = 768,
              out_dim: int = 512, positions: int = 1024,
              blocks: ((int, int, int)...) = ((512, 3, 6), (768, 3, 4), (1024, 3, 3), (2048, 1, 1), (4096, 1, 1)))
    -> (prob: [N, S, target_vocab], alignment: [N, S, T]) {
    """
    The released WMT'14 English to French model: `target` is </s> followed by the translation,
    and `prob[:, t]` is the distribution of the word after `target[:, t]`.
    """
    (keys, values) = Encoder(source; vocab=source_vocab, dim, positions, blocks)
    (y, alignment) = Decoder(target, keys, values; vocab=target_vocab, positions, blocks)
    prob = exp(NextWord(y; vocab=target_vocab, dim=out_dim))
}

model ConvS2STranslate(@dtype(:int64) source: [N, T]; source_vocab: int = 43771,
                       target_vocab: int = 43807, dim: int = 768, out_dim: int = 512,
                       positions: int = 1024,
                       blocks: ((int, int, int)...) = ((512, 3, 6), (768, 3, 4), (1024, 3, 3), (2048, 1, 1), (4096, 1, 1)),
                       beam: int = 5, max_len: int = 200, penalty: float = 1.0, pad: int = 1,
                       eos: int = 2) -> (translation: [N, max_len], score: [N]) {
    """
    Beam search of fairseq: of the 2 `beam` best continuations, those among the first `beam` that
    end with </s> are finished translations and the best `beam` others go on, until `beam`
    translations are finished. `score` is the log probability divided by `length^penalty`.
    """
    let decoder = Decoder(; vocab=target_vocab, positions, blocks)
    let next = NextWord(; vocab=target_vocab, dim=out_dim)
    (keys, values) = Encoder(source; vocab=source_vocab, dim, positions, blocks)
    sentence = FloorDiv(arange(N * beam), beam)
    keys = Gather(keys, sentence)
    values = Gather(values, sentence)
    start = arange(eos + 1, start=eos)
    words = Expand(start, [N * beam, max_len + 1])                      # </s>, then the translation
    translation = Expand(start, [N, max_len])
    score = full([N], -inf)
    finished = Expand(arange(1), [N])                                   # translations per sentence
    # the hypotheses are equal at the start: only one of them may be extended
    scores = Expand(Where(Unsqueeze(arange(beam), axis=0) .== 0, 0.0, -inf), [N, beam])
    word_ids = arange(target_vocab)
    step = arange(1)
    length = ones([1])
    while Any(finished .< beam), max=max_len + 1 {
        # the causal decoder reads the whole prefix again instead of keeping its states
        (y, _) = decoder(words, keys, values)
        log_probs = next(Gather(y, step[0]; axis=1))
        is_end = word_ids .== eos
        barred = (word_ids .== pad) .| (is_end .& (step .< 1)) .| (!is_end .& (step .>= max_len))
        total = Unsqueeze(scores, axis=2) .+ Rearrange(Where(barred, -inf, log_probs), [(N, beam), V], [N, beam, V])
        (best, index) = TopK(Rearrange(total, [N, B, V], [N, (B, V)]), k=2beam)
        row = FloorDiv(index, target_vocab) .+ Unsqueeze(arange(N) * beam, axis=1)
        word = Mod(index, target_vocab)
        ends = (word .== eos) .& (best .> -inf)
        # finished translations: at most `beam` per sentence
        first = ends .& (arange(2beam) .< beam)
        counted = CumSum(Where(first, 1, 0); axis=1) .+ Unsqueeze(finished, axis=1)
        taken = first .& (counted .<= beam)
        (top, at) = TopK(Where(taken, best ./ length.^penalty, -inf), k=1)
        prefix = Gather(words, GatherElements(row, at; axis=1)[:, 0])[:, 1:end]
        better = top .> Unsqueeze(score, axis=1)
        translation = Where(better, Where(arange(max_len) .< step, prefix, eos), translation)
        score = max(score, top[:, 0])
        finished = min(counted[:, -1], beam)
        # the best continuations that go on
        (_, open) = TopK(arange(2beam) .+ Where(ends, 2beam, 0), k=beam, largest=false)
        scores = GatherElements(best, open; axis=1)
        words = Gather(words, Reshape(GatherElements(row, open; axis=1), [N * beam]))
        step = step + 1
        length = length + 1
        words = Where(Unsqueeze(arange(max_len + 1), axis=0) .== step,
                      Reshape(GatherElements(word, open; axis=1), [N * beam, 1]), words)
    }
}
```

- **Fidelity:** faithful: the model `fconv_wmt_en_fr` released with `fairseq` and the beam search of
  its sequence generator (beam 5, at most 200 units, score divided by the length). 265,738,015
  parameters, exactly the released checkpoint with the weight normalization folded in. The paper's
  text lists five blocks of 512 units, which makes 14 layers instead of the stated 15; the released
  model has six. The search reads the whole prefix again in every step instead of shifting stored
  states, which gives the same result. Left out: dropout, the gradient scaling of the encoder,
  padding masks, the byte-pair encoding and the replacement of unknown words.
- **Std ops:** `Embedding`, `arange`, `Conv`, `Split`, `sigmoid`, `Linear`, `sqrt`, `Softmax`,
  `Sum`, `Stack`, `LogSoftmax`, `exp`, `FloorDiv`, `Gather`, `Expand`, `full`, `Where`, `Unsqueeze`,
  `ones`, `Any`, `Rearrange`, `TopK`, `Mod`, `CumSum`, `GatherElements`, `max`, `min`, `Reshape`.
- **Local layers:** `Positions`, `GatedConv`, `Shortcut`, `Encoder`, `Attention`, `Decoder`,
  `NextWord`.
- **ONNX:** both models export with `sinnd-onnx` (618 and 194 nodes; the search is a `Loop`). With
  the released weights the export translates three English sentences like a PyTorch transcription of
  `fairseq` (*"The committee will vote on the proposal next week ."* becomes *"La commission votera
  sur la proposition la semaine prochaine ."*), with scores and probabilities equal within 8e-7.
  With random weights at a small size the probabilities agree within 5e-8, and the search returns
  the same translations for beams 1, 3, 4 and 5 and three length penalties (120 sentences).

## References

- **Paper:** Jonas Gehring, Michael Auli, David Grangier, Denis Yarats, Yann N. Dauphin,
  "Convolutional Sequence to Sequence Learning", ICML 2017. <https://arxiv.org/abs/1705.03122>
- **Code:** the original Torch implementation <https://github.com/facebookresearch/fairseq-lua>
- **Reference implementation:** `fairseq`, PyTorch, with released models
  <https://github.com/facebookresearch/fairseq/tree/main/examples/conv_seq2seq>
- **Further reading:** Yann N. Dauphin, Angela Fan, Michael Auli, David Grangier, "Language Modeling
  with Gated Convolutional Networks", 2016 <https://arxiv.org/abs/1612.08083>; Tim Salimans,
  Diederik P. Kingma, "Weight Normalization: A Simple Reparameterization to Accelerate Training of
  Deep Neural Networks", 2016 <https://arxiv.org/abs/1602.07868>; Nal Kalchbrenner et al., "Neural
  Machine Translation in Linear Time", 2016 <https://arxiv.org/abs/1610.10099>
