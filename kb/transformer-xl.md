---
name: Transformer-XL
aliases: [Transformer XL]
authors: [Zihang Dai, Zhilin Yang, Yiming Yang, Jaime Carbonell, Quoc V. Le, et al.]
organization: [Carnegie Mellon University, Google Brain]
published: 2019-01-09
venue: ACL 2019
field: language
fields: [sequence]
tags: [transformer, self-attention, language-modeling, relative-position-encoding, segment-recurrence, memory, autoregressive, long-context]
parameters:
  Transformer-XL Standard (WikiText-103): 151M
  Transformer-XL Large (WikiText-103): 257M
  Transformer-XL 24L (enwik8): 277M
license: Apache-2.0
sinnd: faithful
---

# Transformer-XL

Transformer-XL is a decoder-only Transformer language model that breaks the fixed-length context of
its predecessor: it caches the hidden states of earlier segments and attends to them as memory, and
replaces absolute position encodings by relative ones so those cached states stay valid. It set the
state of the art on WikiText-103 (18.3 perplexity) and on character-level enwiki8 (0.99 bpc), and
its backbone carried over into XLNet.

## Purpose and applications

A Transformer language model has to fit its context into one segment of a few hundred tokens, so it
cannot learn dependencies longer than that, and because consecutive segments are processed
independently, the text is cut at arbitrary points (the *context fragmentation* problem). Sliding
the context by one position during evaluation fixes the quality but costs a full forward pass per
token. Transformer-XL keeps what the previous segment computed: its hidden states are prepended to
the current segment as attention keys and values (*segment-level recurrence*) with the gradient
stopped, which extends the context to several segments at the cost of one pass per segment, and
makes evaluation up to 1,874 times faster than the vanilla model (Table 9). Today the idea lives on
in long-context language models (memory caches, compressive and recurrent-memory variants), in the
XLNet pre-training recipe, and in the streaming and cache-based inference of every chat model.

## Key innovations

- **Segment-level recurrence with state reuse** (§3.2): the hidden states of the previous segment
  are cached and concatenated to the current segment before the key and value projections, so every
  layer sees a context of `mem_len + tgt_len` positions; the recurrent dependency shifts one layer
  down per segment, so the reachable context grows as `O(layers × segment length)` like truncated
  backpropagation through time.
- **Relative positional encoding across segments** (§3.3): absolute position encodings would give
  `x_{τ,j}` and `x_{τ+1,j}` the same positions, so the score of query `i` for key `j` uses the
  sinusoid encoding `R_{i-j}` instead. The content and position keys get separate matrices
  (`W_{k,E}`, `W_{k,R}`), and the two terms that the query would contribute are replaced by learned
  per-head vectors `u` (content bias) and `v` (position bias), which is what makes a model trained
  on one memory length generalize to a longer one at test time.
- **The `_rel_shift` trick**: `q_i · R_{i-j}` is computed for all pairs with one matrix product and
  realigned by a zero-padded transpose, so relative attention costs one extra matrix product per
  layer, not a loop over distances.

## Architecture

The model is the Transformer decoder without a cross-attention sublayer and without absolute
positions. Each of the `N` layers holds relative multi-head self-attention and a position-wise
feed-forward network of width `4H`, both post-norm (layer norm after the residual). The cache of
layer `n` for the next segment is the *input* activation of layer `n` of the current segment.
Reference variant: the released WikiText-103 model (`sota/wt103.sh`, the paper's "Transformer-XL
Large"), 18 layers, width 1,024, 16 heads of 64, feed-forward width 4,096, a 267,735-word vocabulary
with adaptive input and softmax, and at evaluation segments of 128 tokens with a memory of 1,600,
distances clamped at 1,000 and the same attention length for every token.

| Stage | Operation | Output shape |
|---|---|---|
| Input | word ids of one segment, cached states of the previous segments per layer | `[N, 128]`, `[18, N, 1600, 1024]` |
| Embedding | adaptive table of four clusters, projected to the width, scaled by `sqrt(dim)` | `[N, 128, 1024]` |
| Block ×18 | relative attention over memory and segment (`q·k`, `q·r`, `u`, `v`, causal mask), ReLU feed-forward, post-norm | `[N, 128, 1024]` |
| Head | adaptive softmax: cluster scores, then the words of each cluster | `[N, 128, 267735]` |
| Memory | the layer inputs of this segment, appended to the memory and trimmed | `[18, N, 1600, 1024]` |

## Features

- Context of `mem_len + tgt_len` per layer, and `O(layers × mem_len)` overall; memory length is a
  deployment choice, not part of the trained parameters, so evaluation can use a memory several
  times longer than training (the paper trains on 384 positions and evaluates with 1,600).
- Decoder-only and causal, so the same weights serve language modeling, scoring and, with the query
  stream of [XLNet](xlnet.md), masked pre-training.
- No absolute position table, so a checkpoint works at any segment length; no positional input at
  all besides the relative encodings inside attention.
- Streaming inference: a state of `O(layers × mem_len × width)` floats is the whole cache, one pass
  per segment instead of one per token.
- Released weights are the WikiText-103 model (`transfo-xl-wt103`: 18 layers, width 1024, adaptive
  embedding and softmax) for the Hugging Face port; the official repository ships the base and large
  scripts for WikiText-103, enwiki8, text8, One Billion Word and Penn Treebank.
- Dropout 0.1 on embeddings, attention and hidden states (identity at inference), so the exported
  graph is dense; no normalization depends on the batch.

## Compute and data

- **Training data:** WikiText-103, 103M tokens in 28K articles (3.6K tokens each); the paper also
  reports enwik8 (100M bytes), text8 (100M characters), One Billion Word and Penn Treebank.
- **Training cost:** the state-of-the-art models were trained on 32 (enwik8), 32 (text8), 64
  (WikiText-103) and 512 (One Billion Word) TPU cores for two to five days each (`tf/README.md`);
  WikiText-103 uses segments of 384 tokens with a memory of 384 during training and a memory of
  1,600 at evaluation. Cached evaluation is up to 1,874 times faster than the vanilla Transformer
  with a sliding window (Table 9).
- **Results:** Transformer-XL Large (257M): 18.3 test perplexity on WikiText-103, against 20.5 for
  the best previous model (Table 1); 24-layer 277M: 0.99 bpc on enwik8 and 1.08 bpc on text8 (Tables
  2 and 3); 0.8B: 21.8 perplexity on One Billion Word (Table 4); 24M: 54.52 perplexity on Penn
  Treebank without fine-tuning (Table 5). The ablation in Table 6 shows that both the recurrence and
  the relative encodings are needed, and that absolute encodings only work well with the half loss.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Transformer-XL Base | 2019 | 16 layers, width 410, 10 heads, 2100 feed-forward, shared `u`/`v`, a plain softmax: the GPU script `run_wt103_base.sh` | — |
| Transformer-XL 24L | 2019 | 24 layers, 277M, for the character-level enwik8 and text8 results | — |
| Character-level models | 2019 | a vocabulary of 204 bytes or 27 characters, so no adaptive embedding or softmax | — |
| XLNet | 2019 | permutation language modeling with two-stream attention on this backbone | [XLNet](xlnet.md) |
| Compressive Transformer | 2019 | old memories are compressed instead of dropped | — |
| Transformer | 2017 | fixed-length segments with absolute position encodings | [Transformer](transformer.md) |

## Lineage

- **Predecessors:** [Transformer](transformer.md) (the decoder block and the sinusoid encoding the
  relative term reuses), [AWD-LSTM](awd-lstm.md) and other recurrent language models (whose
  truncated backpropagation the segment recurrence imitates), Shaw et al. 2018 (relative position
  representations, without the two bias terms).
- **Successors:** [XLNet](xlnet.md) (same backbone, permutation objective), the long-context
  literature the paper started ([Recurrent Memory Transformer](recurrent-memory-transformer.md) on
  the same backbone, compressive memory, sliding-window hybrids such as Mistral and Gemma) and every
  cached-inference decoder in production. [Gato](gato.md) uses its memory to control robots.

## Strengths and weaknesses

### Strengths

- Extends the context of a Transformer without new parameters and without extra forward passes: the
  memory is reused state, and evaluation is orders of magnitude cheaper than a sliding window.
- Relative encodings keep the cached states meaningful, so a model trained on short segments can be
  evaluated with a memory several times longer, and the perplexity keeps dropping as it grows.
- Plain decoder architecture, so it plugs into any Transformer tooling and, in the paper's
  ablations, beats a vanilla Transformer of the same size on WikiText-103, enwiki8, text8, One
  Billion Word and Penn Treebank.
- The recurrence is orthogonal to other ideas, which is why XLNet, compressive transformers and
  retrieval-style memories all build on it.

### Weaknesses

- The recurrent state is a moving window: every dropped position is forgotten for good, and the
  gradient never crosses a segment boundary, so the effective learned dependency is still bounded.
- Memory costs grow with layers × `mem_len` × width, which is why the paper compares models under
  the same GPU-memory budget and why later work compresses the memory.
- Attention over the extended context is quadratic in `mem_len + tgt_len`, so a longer memory makes
  each segment more expensive, unlike a linear-attention or SSM layer.
- The adaptive embedding and softmax of the word-level models are four tables of different widths
  with their own projections, which makes the released WikiText-103 checkpoint harder to reuse than
  a plain embedding.

## SiNND

```sinnd
import std.nn

layer RelativeAttention(x: [N, T, D], memory: [N, M, D], positions: [K, D], mask: [T, K];
                        heads: int) -> (y: [N, T, D]) {
    """
    Attention of a segment over the memory and itself with relative positions (paper §3.3). The
    score of query `q` for key `k` at distance `d` is `q k + q W r_d + u k + v W r_d`, the four
    terms (a) to (d) of the paper, with the learned vectors `u` and `v`.
    """
    let W = D / heads
    param u: [heads, 1, W]
    param v: [heads, 1, W]
    context = Concat(memory, x, axis=1)
    q = Rearrange(Linear(x, out=D, use_bias=false), [N, T, (heads, W)], [N, heads, T, W])
    k = Rearrange(Linear(context, out=D, use_bias=false), [N, K, (heads, W)], [N, heads, W, K])
    values = Rearrange(Linear(context, out=D, use_bias=false), [N, K, (heads, W)], [N, heads, K, W])
    r = Rearrange(Linear(positions, out=D, use_bias=false), [K, (heads, W)], [heads, W, K])
    scores = (q .+ u) * k + RelativeShift((q .+ v) * r)
    a = Softmax(scores / sqrt(W) .+ mask) * values
    y = Linear(Rearrange(a, [N, heads, T, W], [N, T, (heads, W)]), out=D, use_bias=false)
}

layer DecoderLayer(x: [N, T, D], memory: [N, M, D], positions: [K, D], mask: [T, K];
                   heads: int, hidden: int) -> (y: [N, T, D]) {
    """Relative attention and a feed-forward network, each normalized after its residual."""
    x = LayerNorm(x + RelativeAttention(x, memory, positions, mask; heads), eps=1e-12)
    y = LayerNorm(x + MLP(x; hidden, act=ReLU), eps=1e-12)
}

layer Scores(h: [N, T, D], projection: [E, D], table: [V, E]) -> (y: [N, T, V]) {
    """Scores of the words of one cluster: the transposed projection and embedding table, and a bias."""
    param bias: [V]
    y = h * projection' * table' .+ bias
}

model TransformerXL(@dtype(:int64) ids: [N, T], memory: [layers, N, M, dim];
                    vocab: int = 267735, cutoffs: (int...) = (20000, 40000, 200000),
                    shrink: int = 4, dim: int = 1024, layers: int = 18, heads: int = 16,
                    hidden: int = 4096, clamp: int = 1000)
    -> (log_prob: [N, T, vocab], next_memory: [layers, N, M, dim]) {
    """
    Transformer-XL Large for WikiText-103: `log_prob[:, t]` scores the word after `ids[:, t]`.
    `memory` holds the inputs of every layer for the last `M` words before the segment (zeros at the
    start of a text) and `next_memory` those for the next segment. The words are sorted by
    frequency; every cluster of rarer words has embeddings `shrink` times narrower than the last.
    """
    param head_projection: [dim, dim]
    let bounds = [0, cutoffs..., vocab]
    let clusters = len(cutoffs) + 1
    let tables = for i in 0:clusters {
        yield Embedding(; num=bounds[i + 1] - bounds[i], dim=dim ÷ shrink^i)
    }
    let projections = for i in 0:clusters {
        yield Linear(; out=dim, use_bias=false)
    }
    group "Adaptive embedding" {
        x = zeros([N, T, dim])
        for i in 0:clusters {
            inside = (ids .>= bounds[i]) .& (ids .< bounds[i + 1])
            row = min(max(ids - bounds[i], 0), bounds[i + 1] - bounds[i] - 1)
            x = Where(Unsqueeze(inside, axis=2), projections[i](tables[i](row)), x)
        }
        x = x * sqrt(dim)
    }
    # the keys are the memory and the segment; every word sees itself and the `M` words before it
    let K = M + T
    distance = Unsqueeze(arange(T) + M, axis=1) .- Unsqueeze(arange(K), axis=0)
    mask = Where((distance .< 0) .| (distance .> M), -inf, 0.0)
    positions = SinusoidalPositions(min(arange(-1, start=K - 1, step=-1.0), clamp); dim, order=:sin_cos)
    states = for i in 0:layers {
        inputs = Concat(memory[i], x, axis=1)[:, T:end]
        x = DecoderLayer(x, memory[i], positions, mask; heads, hidden)
        yield inputs
    }
    next_memory = Stack(states..., axis=0)
    group "Adaptive softmax" {
        # the first cluster also holds the probability of each other cluster
        head = Concat(Scores(x, head_projection, tables[0].weight),
                      Linear(x * head_projection', out=clusters - 1), axis=2)
        head = LogSoftmax(head)
        parts = for i in 0:clusters {
            if i == 0 {
                part = head[..., 0:bounds[1]]
            } else {
                part = LogSoftmax(Scores(x, projections[i].weight, tables[i].weight))
                part = part .+ head[..., bounds[1] + i - 1:bounds[1] + i]
            }
            yield part
        }
        log_prob = Concat(parts..., axis=2)
    }
}
```

- **Fidelity:** faithful to the released WikiText-103 model (`transfo-xl-wt103`, the paper's
  Transformer-XL Large): 18 layers, width 1,024, 16 heads of 64, feed-forward 4,096, per-layer
  `u`/`v` biases (`untie_r`), the adaptive embedding and softmax with the cutoffs 20,000, 40,000 and
  200,000 and widths divided by four per cluster, and the evaluation settings of `sota/wt103.sh`
  (memory 1,600, distances clamped at 1,000, the same attention length for every token). 285,205,322
  parameters, those of the checkpoint (the paper counts 257M for this model).
  `cutoffs=(), shrink=1, dim=410, layers=16, heads=10, hidden=2100, clamp=-1` with a plain embedding
  is the base model of `run_wt103_base.sh`. Left out: dropout 0.1 (identity at inference), the
  trimming of the memory to `mem_len` after a longer prefix (the graph takes the last `M` states as
  its memory input) and the word pieces, which are whole words here.
- **Memory:** the memory of a layer is its *input*, not its output, and every layer gets the same
  relative positions. `next_memory` is the input of the segment appended to the memory and cut to
  its length, so a text is read segment by segment with the state of the last call.
- **Masks:** the block masks a key that lies more than `M` positions before the query as well, the
  `same_length` evaluation of the release, which gives every token the same context length. Without
  it the first tokens of a segment would see more of the text than the last ones.
- **Std ops:** `Concat`, `Rearrange`, `Linear`, `RelativeShift`, `Softmax`, `sqrt`, `LayerNorm`,
  `MLP`, `ReLU`, `Embedding`, `zeros`, `min`, `max`, `Where`, `Unsqueeze`, `arange`,
  `SinusoidalPositions`, `Stack`, `LogSoftmax`.
- **Local layers:** `RelativeAttention` (the four terms of Equation 6), `DecoderLayer` and `Scores`
  (the words of one cluster of the adaptive softmax).
- **ONNX:** exports with `sinnd-onnx` at opset 23 / IR 11 in 975 nodes. With the released weights
  the export in onnxruntime matches a transcription of `tf/model.py` within 4.2e-5 on log
  probabilities of range −46 to 0 and 3.9e-5 on the cached memory, over three segment sizes and two
  consecutive segments each, with the same argmax everywhere; a 3-layer, 16-wide copy matches within
  5.7e-6. The perplexity of the first paragraph of the WikiText-103 article *Danube* is 19.8, and
  the continuation of *"A few months later"* is grammatical English.

## References

- **Paper:** Zihang Dai, Zhilin Yang, Yiming Yang, Jaime Carbonell, Quoc V. Le, Ruslan
  Salakhutdinov, "Transformer-XL: Attentive Language Models Beyond a Fixed-Length Context", ACL
  2019. <https://arxiv.org/abs/1901.02860>
- **Code:** <https://github.com/kimiyoung/transformer-xl> (`tf/model.py` and
  `pytorch/mem_transformer.py`, Apache-2.0)
- **Reference implementation:** the Hugging Face port `TransfoXLLMHeadModel` (removed in
  transformers 5) with the released checkpoint <https://huggingface.co/transfo-xl/transfo-xl-wt103>
- **Further reading:** Jack W. Rae, Anna Potapenko, Siddhant M. Jayakumar, Timothy P. Lillicrap,
  "Compressive Transformers for Long-Range Sequence Modelling", ICLR 2020,
  <https://arxiv.org/abs/1911.05507>; Zhilin Yang, Zihang Dai, Yiming Yang, Jaime Carbonell, Ruslan
  Salakhutdinov, Quoc V. Le, "XLNet: Generalized Autoregressive Pretraining for Language
  Understanding", NeurIPS 2019, <https://arxiv.org/abs/1906.08237>; Alexei Baevski, Michael Auli,
  "Adaptive Input Representations for Neural Language Modeling", ICLR 2019,
  <https://arxiv.org/abs/1809.10853>
