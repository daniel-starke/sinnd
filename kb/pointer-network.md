---
name: Pointer Network
aliases: [Ptr-Net]
authors: [Oriol Vinyals, Meire Fortunato, Navdeep Jaitly]
organization: [Google Brain, UC Berkeley]
published: 2015-06-09
venue: NIPS 2015
field: fundamental
fields: [sequence, language]
tags: [seq2seq, attention, pointer, lstm, combinatorial-optimization]
parameters:
  Ptr-Net, 256 units: 0.66M
sinnd: faithful
---

# Pointer Network

A sequence-to-sequence model whose decoder outputs positions in its input sequence: attention
weights over the encoder states are used directly as the output distribution. Vinyals, Fortunato
and Jaitly (2015) used it to learn approximate solutions of convex hull, Delaunay triangulation
and travelling salesman problems whose output vocabulary grows with the input length.

## Purpose and applications

Built for problems whose outputs are indices into the input, such as sorting, geometric problems
and routing, which ordinary sequence-to-sequence models cannot express because their output
dictionary has a fixed size. Pointers are used today in neural combinatorial optimization (routing
and scheduling, trained with reinforcement learning), in copy mechanisms of summarization and
dialogue models (pointer-generator networks), in extractive question answering (start and end
pointers) and in dependency parsing.

## Key innovations

- **Attention as output**: `u_j^i = vᵀ tanh(W1 e_j + W2 d_i)` and `p(C_i | C_1, ..., C_{i-1}, P) =
  softmax(u^i)`; the softmax over the `n` input positions is the prediction itself, not a weighting
  that blends encoder states into a context.
- **Output dictionary of variable size**: one model handles inputs of any length and generalizes
  to lengths not seen in training (convex hulls of 500 points after training on 5 to 50).

## Architecture

An LSTM encoder reads the input points `P_1..P_n`; a separate LSTM decoder starts from the
encoder's final state and the special input `⇒`. At every step the decoder state `d_i` is compared
with every encoder state `e_j` by additive attention, and the softmax over the positions is the
pointer distribution. The input of the next step is the point the decoder pointed to (the target
point in training); a special token ends the output. Reference variant: single-layer LSTMs of 256
units, greedy decoding of `n` pointers (a TSP tour).

| Stage | Operation | Output shape |
|---|---|---|
| Input | 2-D points in `[0, 1]²` | `[N, T, 2]` |
| Encoder | LSTM, 256 units | `[N, T, 256]` |
| Decoder step | LSTM cell on the previously selected point | `[N, 256]` |
| Pointer | `vᵀ tanh(W1 e_j + W2 d_i)` over positions | `[N, T]` per step |
| Output | softmax per step | `[N, T, T]` |

## Features

- Inputs are sequences of vectors of any length; outputs are sequences of input indices.
- Beam search at inference; for TSP the beam only keeps valid tours, otherwise the network
  sometimes repeats or skips cities.
- The output order and the order in which the inputs are presented matter; Vinyals et al. later
  studied set inputs ("Order matters", 2015).

## Compute and data

- **Training data:** one million generated examples per problem: points uniform in the unit
  square with exact convex hulls, Delaunay triangulations, and TSP tours (Held-Karp for `n ≤ 20`,
  approximate solvers for larger `n`).
- **Training cost:** SGD with learning rate 1.0, batch size 128, uniform initialization in
  `[-0.08, 0.08]`, L2 gradient clipping at 2.0; LSTMs of 256 or 512 units.
- **Results:** convex hull with `n = 50`: 72.6% exact and 99.9% area coverage, against 38.9% for an
  LSTM with attention and 1.9% for a plain LSTM; trained on 5 to 50 points, 1.3% exact and 99.2%
  area at `n = 500`. Delaunay `n = 5`: 80.7% exact. TSP `n = 20` (trained on 5 to 20): mean tour
  length 3.88 against 3.83 optimal.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Read-process-write (Order matters) | 2015 | Set encoder with attention steps instead of an order-dependent LSTM encoder | — |
| Neural combinatorial optimization | 2016 | Ptr-Net trained with REINFORCE on tour length, no optimal solutions needed (Bello et al.) | — |
| Pointer-generator network | 2017 | Mixes copying by a pointer with generating from the vocabulary for summarization | — |
| Attention model for routing | 2018 | Transformer encoder and attention decoder with pointers (Kool et al.) | [Transformer](transformer.md) |
| Pointer sentinel mixture model | 2016 | Language model that points to recent words or falls back to the softmax | — |

## Lineage

- **Predecessors:** [sequence to sequence](seq2seq.md) learning, additive attention of
  [RNNsearch](bahdanau-attention.md), [LSTM](lstm.md).
- **Successors:** pointer-generator and copy mechanisms, neural combinatorial optimization with
  reinforcement learning, attention-based routing models, span pointers of extractive question
  answering ([BERT](bert.md)), the selection of units in [AlphaStar](alphastar.md).

## Strengths and weaknesses

### Strengths

- Handles output dictionaries that depend on the input; one model for all input lengths.
- Simple change to sequence-to-sequence models with attention; trained by maximum likelihood.
- Learns useful approximate algorithms from data alone and generalizes beyond the training
  lengths on convex hulls.

### Weaknesses

- Needs (near-)optimal solutions as supervision; for NP-hard problems later work moved to
  reinforcement learning.
- Generalization breaks down on harder problems (TSP beyond 30 to 40 cities) and long outputs;
  decoding is sequential.
- The LSTM encoder makes the result depend on the input order; transformer encoders without
  positions remove this.

## SiNND

```sinnd
import std.nn

layer Pointer(keys: [N, T, H], d: [N, H]) -> (scores: [N, T]) {
    """Attention used as pointer: `u_j = vᵀ tanh(W1 e_j + W2 d_i)` over the input positions."""
    query = Unsqueeze(Linear(d, out=H, use_bias=false), axis=1)             # W2 d_i
    scores = Squeeze(Linear(tanh(keys .+ query), out=1, use_bias=false), axis=-1)
}

model PointerNetwork(points: [N, T, 2]; hidden: int = 256) -> (pointers: [N, T, T]) {
    """Greedy decoding of T pointers (a TSP tour) with single-layer LSTMs of 256 units."""
    (e, h, c) = LSTM(points; hidden)                                 # encoder: e_j
    keys = Linear(e, out=hidden, use_bias=false)                            # W1 e_j
    param start: [2]
    """Input of the first decoder step, the paper's ⇒ symbol."""
    input = zeros([N, 2]) .+ start
    positions = Unsqueeze(arange(stop=T), axis=0)                           # [1, T]
    pointers = scan step in points, axis=1 {
        (h, c) = LSTMCell(input, h, c; hidden)                       # decoder: d_i
        scores = Pointer(keys, h)
        chosen = ArgMax(scores, axis=-1, keepdims=true)                     # C_i: [N, 1]
        selected = Where(positions .== chosen, 1.0, 0.0)                    # one-hot of C_i
        input = Sum(Unsqueeze(selected, axis=-1) .* points, axes=1)         # P_(C_i): [N, 2]
        yield Softmax(scores, axis=-1)                                      # p(C_i | C_<i, P)
    }
}
```

- **Fidelity:** faithful: the Ptr-Net of the paper with single-layer LSTMs of 256 units and
  additive pointer attention, decoding greedily `T` steps (a tour of a TSP instance; convex hulls
  stop at an end token, which is left out) and feeding back the selected point; the scan over
  `points` only sets the number of steps. 663,810 parameters with the std LSTM's two bias vectors.
  Training with teacher forcing, beam search and the restriction to valid tours are left out.
- **Std ops:** `LSTM`, `LSTMCell`, `Linear`, `ArgMax`, `Where`, `arange`, `Softmax`, `Sum`,
  `Unsqueeze`, `Squeeze`, `tanh`, `zeros`.
- **Local layers:** `Pointer`.
- **ONNX:** exports with `sinnd-onnx` (`--weights random` runs in onnxruntime).

## References

- **Paper:** Oriol Vinyals, Meire Fortunato, Navdeep Jaitly, "Pointer networks", NIPS 2015.
  <https://arxiv.org/abs/1506.03134>
- **Code:** no official code was released.
- **Reference implementation:** Pointer Networks for convex hulls in TensorFlow
  <https://github.com/jingxil/Pointer-Networks>
- **Further reading:** Vinyals, Bengio, Kudlur, "Order matters: sequence to sequence for sets",
  ICLR 2016, <https://arxiv.org/abs/1511.06391>; Bello et al., "Neural combinatorial optimization
  with reinforcement learning", arXiv 2016, <https://arxiv.org/abs/1611.09940>; See, Liu,
  Manning, "Get to the point: summarization with pointer-generator networks", ACL 2017,
  <https://arxiv.org/abs/1704.04368>; Kool, van Hoof, Welling, "Attention, learn to solve routing
  problems!", ICLR 2019, <https://arxiv.org/abs/1803.08475>
