---
name: Recurrent Memory Transformer
aliases: [RMT]
authors: [Aydar Bulatov, Yuri Kuratov, Mikhail S. Burtsev]
organization: [Moscow Institute of Physics and Technology, AIRI]
published: 2022-07-14
venue: NeurIPS 2022
field: language
fields: [sequence]
tags: [transformer, memory, memory-tokens, segment-recurrence, long-context, decoder-only, language-model, algorithmic-tasks]
parameters:
  RMT WikiText-103 (16 layers): 151.1M
license: Apache-2.0
sinnd: faithful
---

# Recurrent Memory Transformer

The Recurrent Memory Transformer (RMT) adds memory to a Transformer without touching the
Transformer: a block of learned `[mem]` tokens is prepended to every segment and the same block is
appended again, the appended block is the model's output that becomes the next segment's read
memory, and the whole sequence is processed segment by segment. Gradients flow through the memory
across segments, so the model learns what to write. With 10 to 25 memory vectors it comes close to
Transformer-XL with a cache of 75 tokens on WikiText-103, and it beats Transformer-XL on copy,
reverse and quadratic-equation tasks over many segments.

## Purpose and applications

A Transformer language model is limited by its context window, and the architectures that extend it
all pay in some currency. [Transformer-XL](transformer-xl.md) caches the hidden states of earlier
segments per layer, so its memory is `layers × segment` vectors and its reach is bounded by the
network depth; sparse and windowed attention redesign the attention pattern; memory layers and
recurrent cells add parameters. RMT is the minimal version: it keeps the decoder block exactly as it
is and adds memory only to the input and output *sequences*, as learned tokens.

The mechanism targets three settings. Long-sequence language modelling, where RMT comes close to
Transformer-XL with less memory and combines with its cache (23.99 perplexity on WikiText-103 with a
150-token cache plus ten memory tokens). Algorithmic tasks that need information from the whole
input — copy, reverse, associative retrieval, quadratic equations — where the non-recurrent
baselines collapse once the input is split into several segments. And long-document fine-tuning: the
paper adds ten memory tokens and the recurrence to already pre-trained BERT, RoBERTa, DeBERTa and T5
and reaches 98.11 F1 on Hyperpartisan news without pre-training from scratch. The follow-up
plug-and-play version (Bulatov et al., 2023) applies the same idea to a pre-trained BERT and keeps
facts over two million tokens.

## Key innovations

- **Memory as sequence positions** (Section 3): `m` memory vectors, learned ones for the first
  segment, are concatenated at the beginning of the segment and the same vectors again at the end,
  so a segment is `[read; tokens; write]`. Nothing in the Transformer changes; the attention mask
  does the work. The read block lets the tokens attend to the previous segment's state, and the
  write block, being after all tokens, can attend to the whole segment and update that state.
  Putting memory at the start alone fails in a decoder, because the causal mask prevents the tokens
  from writing to it.
- **Segment-level recurrence through the memory** (Section 3): the last layer's write block becomes
  the next segment's read block. Unlike Transformer-XL's stop-gradient cache, RMT backpropagates
  through the memory for a configurable number of previous segments (`mem_backprop_depth`, BPTT-0 to
  BPTT-4), which the paper shows is what makes the memory learn to compress: on WikiText-103, memory
  10 improves from 26.85 (BPTT-0) to 25.04 perplexity (BPTT-3).
- **Memory that is deep, not wide**: the state is `m × d` vectors per segment regardless of depth,
  and every segment's memory passes through all `N` layers, so after `τ` segments it is effectively
  `τ × N` layers deep. Transformer-XL caches `N × m` vectors per segment.
- **Learned read/write patterns**: attention maps (Fig. 6) show the model writing the segment into
  memory in input order for copy and in reverse order for reverse, reading it back to generate, and
  rewriting read memory into write memory when the sequence has many segments.

## Architecture

RMT is a decoder-only Transformer-XL with relative positions and a memory block on both ends of each
segment. Reference variant: the WikiText-103 base geometry of the release (`run_wt103_base.sh` with
`--num_mem_tokens 10`), 16 post-norm layers of width 410 with ten heads of size 41, a 2100-wide ReLU
feed-forward, segments of 150 tokens, ten memory tokens and a 267,735-token vocabulary; RMT BPTT-3
with this setting reaches 25.04 perplexity.

| Stage | Operation | Output shape |
|---|---|---|
| Input | word ids of `S` segments | `[N, S, 150]` |
| Embedding | word table, scaled by `√410` | `[N, S, 150, 410]` |
| Segment | concatenate read memory, tokens and write memory | `[N, 170, 410]` |
| Block ×16 | relative attention over the 170 positions, ReLU feed-forward, post-norm | `[N, 170, 410]` |
| Output | word block → adaptive softmax with the word table | `[N, S, 150, 267735]` |
| Memory | write block of the last layer, the next segment's read block | `[N, 10, 410]` |

The mask of Section 3 (the release's `dec_attn_mask`): read-memory rows see the read block, token
rows see the read block and the earlier tokens, and write-memory rows see the whole segment; both
memory blocks attend bidirectionally within themselves. The adaptive softmax first chooses among the
20,000 most frequent words and three clusters of rarer words, then a word of the cluster. The first
segment starts from the learned `[mem]` parameter repeated over the batch. The paper reports the
recurrence with the plain decoder and, separately, on top of the Transformer-XL cache; the block is
the former.

## Features

- Drop-in memory: the backbone is untouched, so the same block fine-tunes a pre-trained encoder
  (BERT, RoBERTa, DeBERTa, T5 in the Hyperpartisan experiment) or trains a decoder from scratch.
- Constant state per segment: `m × d` floats, ten vectors in the reference setting, against
  `layers × m × d` for a Transformer-XL cache of `m` tokens; inference is one pass per segment.
- Context length set at inference by the number of segments; on the copy task RMT still solves a
  sequence of 360 tokens cut into nine segments, where Transformer-XL has fallen to the baseline
  without memory.
- Trained end to end with backpropagation through time over the memory; the unroll depth trades GPU
  memory for quality and is the one new training hyper-parameter.
- No released checkpoints of the language models; the code is the Transformer-XL PyTorch repository
  with the memory tokens added (Apache-2.0).

## Compute and data

- **Training data:** WikiText-103 (103M words, 28K articles), enwik8 (100M bytes of Wikipedia XML),
  synthetic copy, reverse, associative retrieval and quadratic-equation sets, and the Hyperpartisan
  news benchmark (split of Beltagy et al.).
- **Training cost:** WikiText-103 and enwik8 on two A100 80GB GPUs, 10 to 30 hours per run; the
  algorithmic tasks on a GTX 1080 Ti and one to three V100s, one hour to four days. The language
  models follow the Transformer-XL recipe: Adam at 2.5e-4 with a linear schedule, 200K steps for
  WikiText-103 and 400K for enwik8, 16-layer WikiText-103 and 12-layer enwik8 models.
- **Results:** WikiText-103, segments of 150: RMT BPTT-3 with 10 memory tokens 25.04 perplexity
  against 24.12 for Transformer-XL with a 150-token cache, 24.68 with 75, 25.57 with 25 and 29.95
  for the memoryless baseline; Transformer-XL + RMT (150-token cache plus 10 memory tokens) 23.99
  after twice the training steps. With 50-token segments, RMT BPTT-3 with 10 memory tokens reaches
  26.37 against 25.66 for a 100-token Transformer-XL cache. enwik8, 128-character segments: RMT
  BPTT-2 with 10 memory tokens 1.228 bits per character against 1.230 for a 40-token Transformer-XL
  cache (1.071 for the 512/512 Transformer-XL). Copy and reverse stay near 1.0 per-character
  accuracy to nine segments, and the quadratic-equation task is solved at 0.99 with six segments
  against 0.93 for Transformer-XL. On associative retrieval RMT is slightly better up to four
  segments and worse with five. Hyperpartisan: 98.11 F1 for RMT RoBERTa-base over four segments
  (94.87 with one), against 96.60 for ERNIE-Doc-Large, 96.15 for Graph-RoBERTa, 94.80 for Longformer
  and 92.20 for BigBird.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| RMT BPTT-0 to BPTT-4 | 2022 | §5 and Appendix A.5: the number of previous segments whose gradient reaches the memory; deeper unrolls improve perplexity (26.85 → 25.04 at memory 10) but need more GPU memory | — |
| Transformer-XL + RMT | 2022 | the cache as short-term and the memory tokens as long-term memory, with an auxiliary loss of weight 0.01 that predicts a special token from memory; 23.99 perplexity on WikiText-103 | [Transformer-XL](transformer-xl.md) |
| Memory Transformer | 2020 | memory tokens without the recurrence and the write block; 29.63 perplexity against 29.95 of the baseline (Table 2) | — |
| RMT for BERT | 2023 | memory tokens and the segment recurrence around a pre-trained BERT, with segments of 512 tokens; facts are kept over 4,096 segments (2,048,000 tokens) | — |
| Block-Recurrent Transformer | 2022 | a recurrent state of up to 2048 vectors per layer, updated by a transformer cell with LSTM-style gates and cross-attention over blocks of tokens; linear in the length | — |
| Compressive Transformer | 2019 | keeps the Transformer-XL cache and compresses the evicted states (pooling or a convolution) into a second one | — |
| Transformer-XL | 2019 | per-layer cache of the previous segment's hidden states with a stop-gradient and no memory tokens | [Transformer-XL](transformer-xl.md) |
| ∞-former | 2021 | unbounded memory as a continuous signal attended by continuous-space attention | — |

## Lineage

- **Predecessors:** [Transformer-XL](transformer-xl.md) (the backbone, the relative position
  encodings and the segment-level recurrence RMT replaces with token memory), the Memory Transformer
  of Burtsev et al. (2020) (memory tokens without recurrence), Staircase Transformer (segment
  recurrence over depth), and the external-memory line from the
  [Neural Turing Machine](neural-turing-machine.md) and [Memory Networks](memory-network.md) that
  RMT trades for plain tokens.
- **Successors:** the RMT for BERT of 2023. [Infini-attention](infini-attention.md) carries a matrix
  per head instead of tokens from segment to segment, and [Titans](titans.md) a small network that
  learns while reading.

## Strengths and weaknesses

### Strengths

- No change to the Transformer: memory is input and output tokens, so it composes with decoders and
  encoders and can be added to pre-trained models.
- Less memory than Transformer-XL for a similar quality: 10 or 25 vectors against a cache of 75
  tokens in every layer on WikiText-103, 5 against 40 on enwik8.
- Recurrence through the memory is trained, not stopped: BPTT over a few segments is worth about 1.8
  perplexity at memory 10, and the state is only `m × d` floats per segment.
- Robust as the segment count grows: copy and reverse stay near perfect to nine segments, where the
  Transformer-XL cache degrades to the baseline, and the quadratic-equation task is solved exactly.
- Orthogonal to the cache, sparse attention and windowing: Transformer-XL + RMT gives the best
  WikiText-103 number in the paper.

### Weaknesses

- The recurrent state is still a fixed-size bottleneck; the paper's own Figure 5b shows the gain
  fading between 5 and 50 memory tokens.
- Training needs BPTT over previous segments, which is the expensive part (the paper reports
  instabilities and out-of-memory runs for larger memory with deep unrolls); inference is cheap.
- The memory has no addressing or structure: what a memory vector holds is only visible in the
  attention maps, and the paper analyses the read/write behaviour that way.
- As a language model it does not reach Transformer-XL with the full cache (25.04 against 24.12 with
  segments of 150 tokens), and no checkpoints were released.

## SiNND

```sinnd
import std.nn

layer RelativeAttention(x: [N, T, D], positions: [T, D], mask: [T, T], u: [heads, 1, W],
                        v: [heads, 1, W]; heads: int) -> (y: [N, T, D]) {
    """
    Attention with relative positions of Transformer-XL. The score of query `q` for key `k` at
    distance `d` is `q k + q W r_d + u k + v W r_d`.
    """
    q = Rearrange(Linear(x, out=D, use_bias=false), [N, T, (heads, W)], [N, heads, T, W])
    k = Rearrange(Linear(x, out=D, use_bias=false), [N, T, (heads, W)], [N, heads, W, T])
    values = Rearrange(Linear(x, out=D, use_bias=false), [N, T, (heads, W)], [N, heads, T, W])
    r = Rearrange(Linear(positions, out=D, use_bias=false), [T, (heads, W)], [heads, W, T])
    scores = (q .+ u) * k + RelativeShift((q .+ v) * r)
    a = Softmax(scores / sqrt(W) .+ mask) * values
    y = Linear(Rearrange(a, [N, heads, T, W], [N, T, (heads, W)]), out=D, use_bias=false)
}

layer DecoderLayer(x: [N, T, D], positions: [T, D], mask: [T, T], u: [heads, 1, W],
                   v: [heads, 1, W]; heads: int, hidden: int) -> (y: [N, T, D]) {
    """Relative attention and a feed-forward network, each normalized after its residual."""
    x = LayerNorm(x + RelativeAttention(x, positions, mask, u, v; heads))
    y = LayerNorm(x + MLP(x; hidden, act=ReLU))
}

model RecurrentMemoryTransformer(@dtype(:int64) ids: [N, S, T]; vocab: int = 267735,
                                 cutoffs: (int...) = (20000, 40000, 200000), dim: int = 410,
                                 layers: int = 16, heads: int = 10, hidden: int = 2100,
                                 memory: int = 10)
    -> (log_prob: [N, S, T, vocab], next_memory: [N, memory, dim]) {
    """
    Recurrent Memory Transformer for WikiText-103. `ids` is a text cut into `S` segments of `T`
    words (150 in the paper); `log_prob[:, s, t]` scores the word after `ids[:, s, t]`. The words
    are sorted by frequency. `next_memory` is what the model kept of the text.
    """
    let W = dim / heads
    let clusters = len(cutoffs)
    let bounds = [0, cutoffs..., vocab]
    param words: [vocab, dim]
    """Word vectors, also the matrix of the output."""
    param bias: [vocab]
    param mem: [memory, dim]
    """The memory before the first segment."""
    param u: [heads, 1, W]
    param v: [heads, 1, W]
    # a segment is [read memory, words, write memory]
    let K = T + 2 * memory
    row = Unsqueeze(arange(K), axis=1)
    col = Unsqueeze(arange(K), axis=0)
    reading = (row .< memory) .& (col .< memory)
    writing = row .>= memory + T
    mask = Where((col .<= row) .| reading .| writing, 0.0, -inf)
    positions = SinusoidalPositions(arange(-1, start=K - 1, step=-1.0); dim, order=:sin_cos)
    kept = Expand(mem, [N, memory, dim])
    h = scan segment in Gather(words, ids) * sqrt(dim), axis=1 {
        x = Concat(kept, segment, kept, axis=1)
        for i in 0:layers {
            x = DecoderLayer(x, positions, mask, u, v; heads, hidden)
        }
        kept = x[:, memory + T:end]
        yield x[:, memory:memory + T]
    }
    next_memory = kept
    group "Adaptive softmax" {
        # the most frequent words and one more score per cluster of rarer words, the last first
        scores = h * words' .+ bias
        head = LogSoftmax(Concat(scores[..., 0:bounds[1]], Linear(h, out=clusters), axis=-1))
        parts = for i in 0:clusters + 1 {
            if i == 0 {
                part = head[..., 0:bounds[1]]
            } else {
                let c = bounds[1] + clusters - i
                part = LogSoftmax(scores[..., bounds[i]:bounds[i + 1]]) .+ head[..., c:c + 1]
            }
            yield part
        }
        log_prob = Concat(parts..., axis=-1)
    }
}
```

- **Fidelity:** faithful to the official code for WikiText-103 (16 layers, adaptive softmax, 10
  memory tokens at both ends) for any number and length of segments. Left out: dropout, the
  combination with the cache of Transformer-XL and the training through several segments.
- **Positions of the memory:** the code shifts the position scores as in a causal decoder, but lets
  the memory tokens at the start see later ones. These pairs get the scores of other positions of
  the next row instead of a distance below 0. The block does the same.
- **Adaptive softmax:** the scripts for WikiText-103 cut the vocabulary at 20,000, 40,000 and
  200,000 words, but all words have vectors of the full width. The code reads the scores of the
  clusters in reverse order, which the block follows.
- **Checked:** there are no released weights. With random weights at three small sizes the log
  probabilities differ by at most 5.7e-6 (range -22 to 0) from a transcription of the official code,
  for 1 to 9 segments, and the memory after the last segment by at most 2.1e-6.
- **Parameters:** 151,111,638: word table 109,771,350, 16 layers of 2,566,650, memory 4,100, and the
  output biases, clusters and the vectors `u` and `v`.
- **Std ops:** `Rearrange`, `Linear`, `RelativeShift`, `Softmax`, `sqrt`, `LayerNorm`, `MLP`,
  `ReLU`, `Unsqueeze`, `arange`, `Where`, `SinusoidalPositions`, `Expand`, `Gather`, `Concat`,
  `LogSoftmax`.
- **Local layers:** `RelativeAttention` and `DecoderLayer`.
- **ONNX:** exports with `sinnd-onnx`: 79 nodes, one of them a `Scan` over the segments that holds
  the 16 layers.

## References

- **Paper:** Aydar Bulatov, Yuri Kuratov, Mikhail S. Burtsev, "Recurrent Memory Transformer",
  NeurIPS 2022. <https://arxiv.org/abs/2207.06881>
- **Code:** <https://github.com/booydar/LM-RMT>
- **Reference implementation:** the Transformer-XL code that it extends
  <https://github.com/kimiyoung/transformer-xl>
- **Further reading:** Aydar Bulatov, Yuri Kuratov, Yermek Kapushev, Mikhail S. Burtsev, "Scaling
  Transformer to 1M tokens and beyond with RMT", 2023 <https://arxiv.org/abs/2304.11062>; Mikhail S.
  Burtsev et al., "Memory Transformer", 2020 <https://arxiv.org/abs/2006.11527>; Jack W. Rae et al.,
  "Compressive Transformers for Long-Range Sequence Modelling", ICLR 2020
  <https://arxiv.org/abs/1911.05507>; DeLesley Hutchins et al., "Block-Recurrent Transformers",
  NeurIPS 2022 <https://arxiv.org/abs/2203.07852>
