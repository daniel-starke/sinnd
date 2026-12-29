---
name: ByteNet
aliases: [Byte Net, Neural Machine Translation in Linear Time]
authors: [Nal Kalchbrenner, Lasse Espeholt, Karen Simonyan, Aäron van den Oord, Alex Graves, et al.]
organization: [Google DeepMind]
published: 2016-10-31
field: language
fields: [sequence]
tags: [cnn, dilated-convolution, masked-convolution, causal-convolution, sequence-to-sequence, char-level, nmt, language-model]
parameters:
  WMT En-De (30 + 30 blocks, d = 800): 273.4M
sinnd: faithful
---

# ByteNet

A character-level translation model without any recurrence: two stacks of dilated one-dimensional
convolutions, the decoder masked so that it never sees a future character, and the decoder stacked
on the encoder at full temporal resolution. Translation runs in time linear in the length of the
sentences, and the model beats the recurrent systems with characters or subwords of its time on the
WMT English to German task.

## Purpose and applications

Recurrent translation models read a sentence one token at a time, so training cannot use the whole
GPU for one sentence, and the signal between two tokens has to travel the full serial distance
between them — the longer the distance, the harder the dependency. Compressing the source into one
fixed-size vector, or pooling over it with attention, adds either a memorization burden or a
quadratic cost in the sequence length. The paper asks for three properties (§2.1): a running time
linear in source plus target length, a source representation that keeps every position (resolution
preserving, no bottleneck), and a signal path between any two tokens that is short and independent
of their distance. Dilated convolutions give all three: every position is computed in parallel, the
receptive field grows exponentially with depth, and the path length between tokens is the depth of
the network.

The ByteNet is the model of the paper; its decoder alone, trained on the Hutter Prize Wikipedia
data, was the best character-level language model reported at the time (1.31 bits/byte, §5). Like
the later [ConvS2S](convs2s.md) and [Transformer](transformer.md), it replaces the recurrence by a
stack of fixed depth that processes all positions of the training text at once and masks the later
target characters.

## Key innovations

- **Dilated convolutions over the whole sequence**: the dilation rate doubles every block up to a
  maximum (16 in the experiments) and the schedule restarts at 1 in each set, so 30 blocks reach a
  receptive field of hundreds of characters with a fixed number of operations per position (§3.5,
  §5).
- **Masked target convolutions**: the decoder's dilated convolution pads zeros on the left only, so
  position `i` sees `t_i` and earlier targets but no future character, while every position is still
  computed at once during training (§3.4).
- **Resolution-preserving stacking**: the decoder sits on top of the encoder representation at the
  same temporal resolution instead of a pooled summary, and the source is padded to the expected
  target length, so the decoder is conditioned at every step with full bandwidth (§3.1, §3.2).
- **Dynamic unfolding**: the encoder produces a representation of length `|t̂| = a|s| + b` (a =
  1.20, b = 0 for English to German, from the measured length correlation ρ = 0.968), and at
  generation the decoder is unfolded step by step over that representation, past its end if
  necessary, until it emits an end-of-sequence symbol (§3.2).
- **Residual blocks**: every dilated convolution is wrapped in a residual block with 1x1
  convolutions for the width change and layer normalization before each activation (§3.6, Fig. 3).

## Architecture

Source and target characters are looked up in embedding tables of width `2d`, where `d = 800` is the
number of inner channels. The source network runs 30 residual blocks in six sets of five with
dilations 1, 2, 4, 8 and 16, each block: layer norm, ReLU, 1x1 convolution to `d`, layer norm, ReLU,
dilated convolution of size 3, layer norm, ReLU, 1x1 convolution to `2d`, plus the block input. The
target embedding at each step is added to the encoder representation of the same step and the sum
runs through 30 masked blocks with the same schedule; after the last block a 1x1 convolution and
ReLU, a 1x1 convolution to the target vocabulary and the softmax produce the next character.
Reference variant: WMT'14 English to German, 296 English and 323 German characters (§6).

| Stage | Operation | Output shape |
|---|---|---|
| Input | source and target characters, padded to the same length, target shifted by one | `[N, T]`, `[N, T]` |
| Embeddings | look-up tables of width `2d = 1600` | `[N, T, 1600]` |
| Encoder | 30 residual blocks, dilations 1, 2, 4, 8, 16 six times, unmasked | `[N, 1600, T]` |
| Conditioning | target embedding plus the encoder representation of the same step | `[N, 1600, T]` |
| Decoder | 30 masked residual blocks with the same dilations, then 1x1 convolution and ReLU | `[N, 1600, T]` |
| Output | 1x1 convolution to 323 characters, softmax over the characters | `[N, T, 323]` |

## Features

- Raw characters, no tokenizer and no word or morpheme segmentation: 296 English and 323 German
  characters (§6).
- Sentence pairs are padded to the next multiple of 50 characters plus 20% of extra source padding
  for dynamic unfolding and bucketed by their padded length; there is no position embedding, the
  order comes from the masked convolutions themselves.
- Training is fully parallel over positions; at inference the encoder runs once and the decoder
  generates character by character over its own prefix, in time linear in the length.
- Translation uses beam search of width 12 over the total likelihood, accepting only candidates that
  end in the end-of-sentence symbol, without length normalization or coverage tracking (§6).
- The same block trains a decoder-only language model with multiplicative units instead of ReLUs
  (Fig. 3 right, §5).

## Compute and data

- **Training data:** the WMT English to German task (the paper names the task and NewsTest 2013 for
  validation, NewsTest 2014 and 2015 for testing; it does not state the size of the training set).
  The language model uses the Hutter Prize Wikipedia split: 90M bytes training, 5M validation, 5M
  test, 205 characters (§5).
- **Training cost:** Adam with learning rate 0.0003 and no schedule for the translation model, beam
  12 for decoding; the language model adds weight decay 0.0001 and dropout 0.1 on the last ReLU, on
  batches of 500-character sequences (100 characters of context, 400 predicted). No hardware or
  training time is reported.
- **Results:** WMT'14 En-De 23.75 BLEU on NewsTest 2014 and 26.26 on NewsTest 2015, 0.521 and 0.532
  bits/character (Tables 2 and 4); GNMT reaches 22.62 with characters and 24.61 with word pieces on
  NewsTest 2014. The ByteNet decoder reaches 1.31 bits/byte on the Hutter Prize test set, below
  recurrent highway networks (1.32) and layer-normalized HyperLSTMs (1.34, Table 3). The first
  version of the paper reported 22.85 and 25.53 BLEU, which the abstract still states.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| ByteNet decoder | 2016 | Decoder only, 30 residual multiplicative blocks, d = 512, 205 characters, 1.31 bits/byte on the Hutter Prize | — |
| Recurrent ByteNet | 2016 | Convolutional source and recurrent target, or both networks recurrent; a strict generalization of the RNN encoder-decoder (§4.1) | — |
| WaveNet | 2016 | Published before: masked dilated convolutions with gated units that generate raw audio | [WaveNet](wavenet.md) |
| ConvS2S | 2017 | Gated linear units, an attention module in every decoder layer and learned position embeddings | [ConvS2S](convs2s.md) |
| Transformer | 2017 | Multi-head self-attention replaces the convolutions; the encoder-decoder stack stays | [Transformer](transformer.md) |

## Lineage

- **Predecessors:** the RNN encoder-decoder of [sequence to sequence](seq2seq.md),
  [WaveNet](wavenet.md) (stacks of dilated masked convolutions);
  [Bahdanau attention](bahdanau-attention.md), whose quadratic cost the paper avoids; the masked
  convolutions of PixelCNN (van den Oord et al., 2016b); dilated (atrous) convolutions (Chen et al.,
  2014; Yu & Koltun, 2015); the multiplicative units of Kalchbrenner et al. (2016b).
- **Successors:** [ConvS2S](convs2s.md), a convolutional encoder-decoder with attention; the
  [Transformer](transformer.md), with a masked decoder but no convolution.

## Strengths and weaknesses

### Strengths

- Linear time in the sequence length and full parallelism over positions during training, with a
  short path between tokens; the encoder is a single parallel pass at inference.
- No fixed-size bottleneck and no attention: the source representation has a vector per position,
  and the learned alignment turns up in the gradients (Fig. 6).
- A fixed depth and width, no recurrence state, so a sentence of any length is the same batch of
  convolutions.
- Short paths: a signal passes at most 60 blocks between any source and target character within the
  receptive field.

### Weaknesses

- The receptive field is finite, 373 characters per 30-block network with kernel 3 by the usual
  count, so dependencies beyond it are invisible; the paper reports 315 for its language model.
- The decoder is autoregressive at inference, one character at a time, and beam search of width 12
  needs 12 forward passes per character.
- No attention means no explicit alignment: word reordering has to be learned by the convolutions
  alone, which the paper shows works but does not expose as a mechanism.
- Two 30-block stacks of 800 channels are 273M parameters.

## SiNND

```sinnd
import std.nn

layer ResidualBlock(x: [N, 2 * width, T]; width: int, dilation: int, causal: bool, kernel: int = 3)
    -> (y: [N, 2 * width, T]) {
    """
    Fig. 3 (left): the layers before the sum narrow the signal to `width` channels, filter it in
    time and widen it again. The masked convolution of the decoder sees no later character.
    """
    let reach = (kernel - 1) * dilation
    h = ReLU(LayerNorm(x; axis=1))
    h = Conv(h; out=width, kernel=(1,))
    h = ReLU(LayerNorm(h; axis=1))
    h = Conv(h; out=width, kernel=(kernel,), dilation=(dilation,),
             pad=ifelse(causal, (reach, 0), (reach ÷ 2, reach - reach ÷ 2)))
    h = ReLU(LayerNorm(h; axis=1))
    y = x + Conv(h; out=2 * width, kernel=(1,))
}

layer Network(x: [N, T, D]; sets: int, causal: bool) -> (y: [N, T, D]) {
    """`sets` times five residual blocks with the dilations 1, 2, 4, 8 and 16."""
    h = x'
    for i in 0:sets {
        for dilation in (1, 2, 4, 8, 16) {
            h = ResidualBlock(h; width=D ÷ 2, dilation, causal)
        }
    }
    y = h'
}

layer Encoder(@dtype(:int64) source: [N, T]; vocab: int, width: int, sets: int)
    -> (y: [N, T, 2 * width]) {
    """The source network. The text is already padded to the estimated length of the translation."""
    y = Network(Embedding(source; num=vocab, dim=2 * width); sets, causal=false)
}

layer Decoder(@dtype(:int64) target: [N, T], encoded: [N, T, D]; vocab: int, sets: int)
    -> (scores: [N, T, vocab]) {
    """The target network on top of the source network: position `t` sees the source up to its field."""
    h = Network(Embedding(target; num=vocab, dim=D) + encoded; sets, causal=true)
    scores = Linear(ReLU(Linear(h, out=D)), out=vocab)
}

model ByteNet(@dtype(:int64) source: [N, T], @dtype(:int64) target: [N, T];
              source_vocab: int = 296, target_vocab: int = 323, width: int = 800, sets: int = 6)
    -> (prob: [N, T, target_vocab]) {
    """
    The WMT English to German model of section 6. `target` starts with a start symbol, and
    `prob[:, t]` is the distribution of the character after `target[:, t]`.
    """
    encoded = Encoder(source; vocab=source_vocab, width, sets)
    prob = Softmax(Decoder(target, encoded; vocab=target_vocab, sets))
}

model ByteNetTranslate(@dtype(:int64) source: [N, S]; source_vocab: int = 296,
                       target_vocab: int = 323, width: int = 800, sets: int = 6, extra: int = 50,
                       beam: int = 12, start: int = 0, eos: int = 1)
    -> (translation: [N, S + extra], score: [N]) {
    """
    Dynamic unfolding (section 3.2) with beam search: the decoder may go on for `extra` steps after
    the end of the source network, without its values. `score` is the total log probability.
    """
    let L = S + extra
    let decoder = Decoder(; vocab=target_vocab, sets)
    encoded = Encoder(source; vocab=source_vocab, width, sets)
    encoded = Concat(encoded, zeros([N, extra, 2 * width]), axis=1)
    sentence = FloorDiv(arange(N * beam), beam)
    encoded = Gather(encoded, sentence)
    words = Expand(arange(start + 1; start), [N * beam, L + 1])
    translation = Expand(arange(eos + 1, start=eos), [N, L])
    score = full([N], -inf)
    # the hypotheses are equal at the start: only one of them may be extended
    scores = Expand(Where(Unsqueeze(arange(beam), axis=0) .== 0, 0.0, -inf), [N, beam])
    is_end = arange(target_vocab) .== eos
    step = arange(1)
    # longer texts are never more probable, so the search ends when no open one is better
    while Any(scores[:, 0] .> score), max=L {
        # the causal decoder reads the whole prefix again instead of keeping its states
        y = decoder(words[:, 0:L], encoded)
        log_probs = LogSoftmax(Gather(y, step[0]; axis=1))
        total = Unsqueeze(scores, axis=2) .+ Rearrange(log_probs, [(N, beam), V], [N, beam, V])
        # the best translation that ends here
        (top, at) = TopK(total[:, :, eos], k=1)
        better = top .> Unsqueeze(score, axis=1)
        prefix = Gather(words, at[:, 0] + arange(N) * beam)[:, 1:end]
        translation = Where(better, Where(arange(L) .< step, prefix, eos), translation)
        score = max(score, top[:, 0])
        # the best texts that go on
        open = Rearrange(Where(is_end, -inf, total), [N, B, V], [N, (B, V)])
        (scores, index) = TopK(open, k=beam)
        row = FloorDiv(index, target_vocab) .+ Unsqueeze(arange(N) * beam, axis=1)
        words = Gather(words, Reshape(row, [N * beam]))
        step = step + 1
        words = Where(Unsqueeze(arange(L + 1), axis=0) .== step,
                      Reshape(Mod(index, target_vocab), [N * beam, 1]), words)
    }
}
```

- **Fidelity:** faithful: the translation model of §6 with 273,445,123 parameters: 4,489,600 per
  block, 990,400 in the two character tables, 3,078,723 in the output layers. The paper gives no
  count and leaves details open. It does not say how the decoder reads the encoder; the block adds
  the source representation to the target embedding, like the implementation of paarthneekhara
  (another one concatenates them). It does not state the ε of the layer normalization (1e-5 here)
  nor whether the convolutions have a bias (they do here). `ByteNetTranslate` is the unfolding of
  §3.2 with beam search (width 12, total log probability, only finished texts). It reads the whole
  prefix again in every step, which gives the same result as keeping states. How ending and open
  texts share the beam is not described: here every step keeps the 12 best open ones and the best
  finished one. The padding of the source is left to the caller. Left out: the language model with
  its multiplicative blocks, and training.
- **Receptive field:** 30 blocks with kernel 3 see `1 + 6 · 2 · (1 + 2 + 4 + 8 + 16) = 373`
  characters; the paper states 315 for its language model with the same dilations.
- **Std ops:** `ReLU`, `LayerNorm`, `Conv`, `Embedding`, `Linear`, `Softmax`, `Concat`, `zeros`,
  `FloorDiv`, `arange`, `Gather`, `Expand`, `full`, `Where`, `Unsqueeze`, `Any`, `LogSoftmax`,
  `Rearrange`, `TopK`, `max`, `Reshape`, `Mod`.
- **Local layers:** `ResidualBlock`, `Network` (the dilation schedule), `Encoder`, `Decoder`.
- **ONNX:** both models export with `sinnd-onnx` (2,417 and 1,258 nodes; the search is a `Loop`). No
  weights were released. With random weights the probabilities agree within 1e-7 with a PyTorch
  transcription at reduced widths (12 and 64 channels, 5 and 30 blocks, up to 150 characters). Nine
  beam searches with a small model give the same texts and scores as a version with lists. The full
  size was not run.

## References

- **Paper:** Nal Kalchbrenner, Lasse Espeholt, Karen Simonyan, Aäron van den Oord, Alex Graves,
  Koray Kavukcuoglu, "Neural Machine Translation in Linear Time", 2016, revised 2017.
  <https://arxiv.org/abs/1610.10099>
- **Code:** no official code or weights were released.
- **Reference implementation:** by third parties,
  <https://github.com/paarthneekhara/byteNet-tensorflow> (TensorFlow),
  <https://github.com/dhpollack/bytenet.pytorch> (PyTorch) and
  <https://github.com/Kyubyong/bytenet_translation> (TensorFlow).
- **Further reading:** Aaron van den Oord et al., "Conditional Image Generation with PixelCNN
  Decoders", 2016. <https://arxiv.org/abs/1606.05328>; Aaron van den Oord et al., "WaveNet: A
  Generative Model for Raw Audio", 2016. <https://arxiv.org/abs/1609.03499>; Fisher Yu, Vladlen
  Koltun, "Multi-Scale Context Aggregation by Dilated Convolutions", ICLR 2016.
  <https://arxiv.org/abs/1511.07122>; Jonas Gehring et al., "Convolutional Sequence to Sequence
  Learning", ICML 2017. <https://arxiv.org/abs/1705.03122>
