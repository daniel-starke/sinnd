---
name: End-to-end memory network
aliases: [MemN2N, Memory network, MemNN]
authors: [Sainbayar Sukhbaatar, Arthur Szlam, Jason Weston, Rob Fergus]
organization: [New York University, Facebook AI Research]
published: 2015-03-31
venue: NIPS 2015
field: fundamental
fields: [language]
tags: [memory-augmented, external-memory, attention, multi-hop, question-answering, weight-tying]
parameters:
  MemN2N bAbI, 3 hops, d = 20: 18,160
sinnd: faithful
---

# End-to-end memory network

A neural network that reads a set of memories, such as the sentences of a story, with soft
attention several times ("hops") before it answers. Sukhbaatar et al. (2015) made the memory
networks of Weston et al. (2014) trainable end to end from question-answer pairs alone, without
supervision of which memories are relevant, and multi-hop attention became a precursor of the
stacked attention layers of [transformers](transformer.md).

## Purpose and applications

Built for reading comprehension and reasoning over a context: the synthetic bAbI question
answering tasks, and language modeling with the previous words as memory. Memory networks were
used for question answering over knowledge bases, dialogue and recommendation; their key-value
attention over memory slots and multi-hop reasoning carried over into attention-based models.

## Key innovations

- **Soft memory addressing trained end to end**: the match `p_i = softmax(uᵀ m_i)` between the
  question state `u` and each input memory `m_i` weights the output memories, `o = Σ p_i c_i`;
  the original memory network needed a hard max and supervision of the supporting facts.
- **Multiple hops**: `u^(k+1) = u^k + o^k` is fed into the next memory layer; more hops improve
  multi-fact reasoning and language modeling.
- **Separate input and output embeddings**: memories are embedded twice, by `A` for addressing
  (keys) and by `C` for reading (values), an early form of key-value attention.
- **Weight tying**: *adjacent* (`A^(k+1) = C^k`, `Wᵀ = C^K`, `B = A^1`) or *layer-wise*
  (RNN-like, the same `A` and `C` in every hop and a linear map `H` between hops).
- **Position and temporal encoding**: words are weighted by position before they are summed
  (`m_i = Σ_j l_j ⊙ A x_ij`), and a learned matrix `T_A(i)` adds the age of each memory; random
  empty memories during training (random noise) regularize the temporal encoding.

## Architecture

The question is embedded by `B` into `u`. In each hop the story sentences are embedded by `A^k`
into input memories and by `C^k` into output memories (with position and temporal encodings); the
softmax of their inner products with `u` gives the attention, whose weighted sum of output
memories is added to `u`. After `K` hops `â = softmax(W u)` predicts the answer word. Reference
variant: bAbI with 3 hops, adjacent tying, `d = 20`, a memory of the 50 most recent sentences and
a vocabulary of 177 words.

| Stage | Operation | Output shape |
|---|---|---|
| Input | story, padded word ids; question | `[N, 50, J]`, `[N, J]` |
| Question | embedding `B` with position encoding, summed over words | `[N, 20]` |
| Memories | embeddings `A^k`, `C^k` with position and temporal encoding | `[N, 50, 20]` each |
| Hop k = 1..3 | attention `softmax(uᵀ m_i)`, `u ← u + Σ p_i c_i` | `[N, 20]` |
| Output | `W u` (softmax), `W = (C^3)ᵀ` | `[N, 177]` |

## Features

- Sets of memories of variable size (padded with a null word whose embedding is zero); the
  attention over memories shows which sentences support each answer.
- Trained from question-answer pairs only (weak supervision); joint training on all bAbI tasks
  with `d = 50`.
- Linear start: training begins without the softmax in the memory layers, which avoids poor local
  minima; results vary across initializations, so the best of ten runs is kept.
- For language modeling the memory holds the previous 25 to 200 words, the query is a constant
  0.1, layer-wise tying is used and half of the units of each hop pass through ReLU.

## Compute and data

- **Training data:** bAbI, 20 tasks with 1,000 or 10,000 training questions each; Penn Treebank
  (929k training words, 10k vocabulary) and Text8 (44k vocabulary).
- **Training cost:** SGD with learning rate 0.01 halved every 25 epochs up to 100 epochs, batch size
  32, gradients clipped to norm 40; weights initialized from `N(0, 0.1)`.
- **Results:** bAbI mean error 12.4% with 1k training examples (joint training with position
  encoding, linear start and random noise) and 6.6% with 10k (per-task training, same options),
  against 6.7% and 3.2% of the strongly supervised memory network. Penn Treebank test perplexity
  111 (7 hops, memory of 200 words), Text8 147 (7 hops, 100 words), better than the LSTM
  baselines (115 and 154).

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Memory networks (MemNN) | 2014 | Hard memory selection with supervision of the supporting facts | — |
| Layer-wise tying | 2015 | Same embeddings in every hop and a linear map `H` between hops (RNN-like) | — |
| Dynamic memory network | 2015 | GRU input and episodic memory modules with attention gates | — |
| Key-value memory network | 2016 | Separate key and value encodings of knowledge-base facts or windows | — |
| Gated end-to-end memory network | 2016 | Learned gates instead of the residual update `u + o` | — |
| Recurrent entity network | 2016 | Parallel gated memory slots updated as the story is read | — |
| Neural Turing Machine | 2014 | Writable memory with content and location addressing | [Neural Turing Machine](neural-turing-machine.md) |

## Lineage

- **Predecessors:** memory networks (Weston, Chopra and Bordes 2014), soft attention of
  [RNNsearch](bahdanau-attention.md), [Neural Turing Machine](neural-turing-machine.md).
- **Successors:** dynamic and key-value memory networks, [Transformer](transformer.md) (stacked
  query-key-value attention), [Titans](titans.md) and other memory-augmented language models.

## Strengths and weaknesses

### Strengths

- End-to-end training without supervision of the supporting facts.
- Multi-hop reasoning over many memories with very few parameters; the attention is
  interpretable.
- Simple, parallel computation over memories, unlike the sequential access of the
  [NTM](neural-turing-machine.md).

### Weaknesses

- Bag-of-words sentence encoding with position weights is crude; fails on several bAbI tasks
  (positional reasoning, path finding) that need more structure.
- Read-only memory; the attention cost grows linearly with the number of memories at every hop.
- Training is sensitive to initialization (linear start, repeated runs); superseded by
  [transformers](transformer.md).

## SiNND

```sinnd
import std.nn

layer Encode(table: [V, D], words: [S..., J], encoding: [J, D]) -> (y: [S..., D]) {
    """Embeds the words of a sentence and sums them with position encoding: `Σ_j l_j ⊙ A x_j`."""
    y = Sum(Gather(table, words) .* encoding, axes=-2)
}

model MemoryNetwork(@dtype(:int64) story: [N, memories, J], @dtype(:int64) question: [N, J];
                    vocab: int = 177, dim: int = 20, hops: int = 3, memories: int = 50,
                    J: int = 12)
    -> (logits: [N, vocab]) {
    """MemN2N for bAbI: three hops with adjacent weight tying, position and temporal encoding."""
    param embedding: [hops + 1, vocab, dim]
    """Embeddings E_0 = B = A^1, E_k = C^k = A^(k+1) and E_K = C^K = Wᵀ."""
    param temporal: [hops + 1, memories, dim]
    """Temporal encodings T_A^k and T_C^k, tied like the embeddings."""
    state encoding: [J, dim]
    """Fixed position encoding `l_kj = (1 - j/J) - (k/d)(1 - 2j/J)`."""
    u = Encode(embedding[0], question, encoding)                            # u^1 = B q: [N, dim]
    for k in 0:hops {
        m = Encode(embedding[k], story, encoding) .+ temporal[k]            # m_i
        c = Encode(embedding[k + 1], story, encoding) .+ temporal[k + 1]    # c_i
        p = Softmax(Sum(m .* Unsqueeze(u, axis=1), axes=-1), axis=-1)       # p_i = softmax(uᵀ m_i)
        u = u + Sum(Unsqueeze(p, axis=-1) .* c, axes=1)                     # u^(k+1) = u^k + o^k
    }
    logits = u * embedding[hops]'                                           # â = softmax(W u)
}
```

- **Fidelity:** faithful: the bAbI model of the paper (3 hops, adjacent tying, position and
  temporal encoding, `d = 20`, memory of 50 sentences, 177 words) with 18,160 parameters and the
  fixed position encoding as `state`. The padded sentence length `J = 12` is a placeholder; the
  null-word constraint (zero embedding of the padding id), random noise and linear start are
  training-time details and left out.
- **Std ops:** `Gather`, `Sum`, `Softmax`, `Unsqueeze`.
- **Local layers:** `Encode`. The embeddings are one `param` read with `Gather` instead of
  `let`-bound `Embedding` instances, because a shared instance binds its input shape at the first
  application (spec §9.2) and the embeddings read both questions and stories.
- **ONNX:** exports with `sinnd-onnx` (`--weights random` runs in onnxruntime).

## References

- **Paper:** Sainbayar Sukhbaatar, Arthur Szlam, Jason Weston, Rob Fergus, "End-to-end memory
  networks", NIPS 2015. <https://arxiv.org/abs/1503.08895>
- **Code:** <https://github.com/facebookarchive/MemNN>
- **Reference implementation:** MemN2N in TensorFlow <https://github.com/domluna/memn2n>
- **Further reading:** Weston, Chopra, Bordes, "Memory networks", ICLR 2015,
  <https://arxiv.org/abs/1410.3916>; Miller et al., "Key-value memory networks for directly
  reading documents", EMNLP 2016, <https://arxiv.org/abs/1606.03126>; Weston et al., "Towards
  AI-complete question answering: a set of prerequisite toy tasks", ICLR 2016,
  <https://arxiv.org/abs/1502.05698>
