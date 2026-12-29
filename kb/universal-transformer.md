---
name: Universal Transformer
aliases: [UT, Universal Transformers]
authors: [Mostafa Dehghani, Stephan Gouws, Oriol Vinyals, Jakob Uszkoreit, Łukasz Kaiser]
organization: [Google Brain, DeepMind]
published: 2018-07-10
venue: ICLR 2019
field: language
fields: [sequence]
tags: [transformer, self-attention, weight-sharing, recurrent-depth, adaptive-computation-time, encoder-decoder, nmt, algorithm-learning]
parameters:
  Universal Transformer base (WMT En-De): 67.3M
  Universal Transformer small (WMT En-De): 26.3M
license: Apache-2.0
sinnd: faithful
---

# Universal Transformer

The Universal Transformer applies one block of self-attention and a transition function over and
over to the representations of all positions. Its weights are shared across the depth, so the number
of steps is a choice and can even differ per token. It beats the [Transformer](transformer.md) on
algorithmic tasks, bAbI and LAMBADA and by 0.9 BLEU on WMT14 English-German with about the same
number of parameters.

## Purpose and applications

A Transformer of `L` layers applies `L` different blocks: its depth, and so the number of sequential
computations per token, is fixed and never adapts to the input. For some tasks the number of steps
should grow with the input: copying or reversing a string, adding numbers, following several
supporting facts in a story. Recurrent networks have that property, but they compute the positions
one after another. The Universal Transformer keeps the parallel computation over the positions and
recurs over the depth instead: it revises the representations of all positions at once, step by
step, with the same parameters. With adaptive computation time (ACT) the model learns how many steps
each position gets. The paper applies it to the bAbI questions, subject-verb agreement, the LAMBADA
language modeling task, the algorithmic tasks Copy, Reverse and Addition, learning to execute
programs, and translation. Looped language models such as Huginn and Ouro take up the idea.

## Key innovations

- **Recurrence over depth with tied weights**: one self-attention block and one transition function,
  shared over all positions and all steps, replace the stack of distinct layers. With a fixed number
  of steps this is a Transformer whose layers share their parameters (§4).
- **Coordinate embeddings of position and time** (Eqs. 6 and 7): every step `t` adds
  `sin(i f) + sin(t f)` and `cos(i f) + cos(t f)` for position `i`, the sums of two sinusoidal
  embeddings.
- **Dynamic halting per position** (§2.2): a scalar halting probability per position and step
  decides when a position is finished; its output weights the steps with these probabilities. On
  bAbI the number of steps grows with the number of supporting facts.
- **Universal computation**: given sufficient memory and a number of steps that depends on the
  length of the input, the model can simulate any Turing machine; the paper reduces a Neural GPU to
  it. A Transformer of fixed depth cannot (§4, Appendix B).

## Architecture

The model is an encoder-decoder. The state of the encoder starts as the scaled embeddings `H^0` of
the source symbols. Each step adds the coordinate embedding `P^t` and applies multi-head
self-attention and the transition function, each with a residual connection and layer normalization
(Eqs. 4 and 5):

`A^t = LayerNorm((H^{t-1} + P^t) + MultiHeadSelfAttention(H^{t-1} + P^t))`,
`H^t = LayerNorm(A^t + Transition(A^t))`.

After `T` steps the decoder runs the same recurrence with a block of its own: masked self-attention,
then attention with queries from the decoder and keys and values from `H^T`, then the transition.
Its input is the target shifted by one position, and a linear map and a softmax give the
distribution of the next symbol (Eq. 8). The transition is a feed-forward network with one ReLU or a
depth-wise separable convolution, depending on the task; the translation model uses the first.

With dynamic halting, a position stops as soon as its halting probabilities add up to more than
`1 - epsilon`; its last step gets the rest of the probability as weight `w_t`, and its output is
updated as `y_t = w_t H^t + (1 - w_t) y_{t-1}` until then. The loop ends when all positions have
stopped or after a maximum number of steps. The text says that the state of a halted position is
copied to the next step; the listing of Appendix C and the code go on transforming it and only keep
its output. Reference variant: the base model for translation, 6 steps, width 1024, 16 heads,
transition width 4096.

| Stage | Operation | Output shape |
|---|---|---|
| Input | source and target token ids | `[N, T]`, `[N, L]` |
| Embedding | shared table times `√1024`; target shifted by one | `[N, T, 1024]`, `[N, L, 1024]` |
| Encoder step x6 | coordinate embedding, self-attention, transition; same weights in all steps | `[N, T, 1024]` |
| Decoder step x6 | coordinate embedding, causal self-attention, attention over the encoder output, transition | `[N, L, 1024]` |
| Output | product with the transposed embedding table, softmax | `[N, L, 37000]` |
| Ponder time | number of encoder steps of each position | `[N, T]` |

## Features

- The number of parameters does not depend on the number of steps, which can also be changed after
  training.
- No position table: the sinusoids of the position are added again in every step. For the
  algorithmic tasks the training starts them at random offsets, so that the model learns relative
  positions (§3.4).
- Dynamic halting reports the ponder time of every position. In the paper's analysis of bAbI it is
  higher for tasks with more supporting facts.
- The code is part of Tensor2Tensor, with configurations but, as far as its documentation tells,
  without trained models.

## Compute and data

- **Training data:** WMT 2014 English-German for translation, in the setup of the
  [Transformer](transformer.md) paper; bAbI with 1,000 and 10,000 examples per task; the
  subject-verb agreement data of Linzen et al. (2016); LAMBADA; generated data for the algorithmic
  tasks (strings of 40 digits) and for learning to execute.
- **Training cost:** the translation models were trained on 8 P100 GPUs, comparable to the
  Transformer base model (Table 7).
- **Results:** WMT14 English-German: 28.9 BLEU (base) and 26.8 (small) against 28.0 for the
  Transformer base model. bAbI, average error with 10,000 examples, trained per task and jointly:
  0.23 and 0.47, with dynamic halting 0.21 and 0.29, against 15.2 and 22.1 for the Transformer; with
  1,000 examples 5.31 and 8.50, with halting 4.55 and 7.78, against 21.8 and 26.8. LAMBADA test
  perplexity: 319 with 6 steps and 142 with dynamic halting, against 7321 for the Transformer (on
  the unfiltered control set 131, 130 and 142). Copy, Reverse and Addition at length 400 after
  training at length 40, character accuracy: 0.91, 0.96 and 0.34 against 0.53, 0.13 and 0.07.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Universal Transformer small | 2018 | Width 512, 8 heads, transition width 2048; 26.8 BLEU | — |
| Universal Transformer big | 2018 | Width 2048 and transition width 8192, a configuration of the code | — |
| Separable convolution | 2018 | Depth-wise separable convolutions of kernels 3 and 5 as transition function | — |
| Adaptive Universal Transformer | 2018 | Dynamic halting in the encoder and the decoder; best on bAbI and LAMBADA, slightly worse on translation | — |
| Highway, skip, GRU and LSTM recurrences | 2018 | Gated updates of the state from step to step, in the official code | — |
| ALBERT | 2019 | BERT with one set of weights for all layers and a fixed depth | [ALBERT](albert.md) |
| Huginn | 2025 | Language model of 3.5B parameters whose recurrent block runs a random number of times in training and longer at test time | — |
| Ouro | 2025 | Looped language models of 1.4B and 2.6B parameters with four passes, an exit gate and an entropy-regularized objective for the depth | — |
| Nanbeige 4.2 | 2026 | Language model with 3B parameters besides the embeddings, whose 22 layers are passed twice | — |

## Lineage

- **Predecessors:** [Transformer](transformer.md) (the block that is tied and repeated), the Neural
  GPU (Kaiser and Sutskever 2015), adaptive computation time (Graves 2016), depth-wise separable
  convolutions ([Xception](xception.md)), [end-to-end memory networks](memory-network.md) with tied
  attention steps, the [Neural Turing Machine](neural-turing-machine.md).
- **Successors:** [ALBERT](albert.md) with shared weights at a fixed depth; the looped language
  models Huginn, Ouro and Nanbeige 4.2.

## Strengths and weaknesses

### Strengths

- Generalizes better than the [Transformer](transformer.md) where the work grows with the input: the
  algorithmic tasks, bAbI and LAMBADA.
- A wide block fits into the parameters of a whole stack: the base model has about as many
  parameters as the Transformer base model at twice its width.
- Halting spends more steps on some positions than on others, and the ponder times can be inspected.
- Stays parallel over the positions, unlike recurrence over time.

### Weaknesses

- The parameters are shared, the computation is not: six steps of width 1024 cost about four times
  the multiplications of the Transformer base model.
- Dynamic halting slightly lowers the translation quality (§1).
- With many steps still far from solving the algorithmic tasks: 0.35, 0.46 and 0.02 of the sequences
  are right, where a Neural GPU with a curriculum solves them.
- Halting adds the ponder time to the training loss, with a weight to be chosen.

## SiNND

```sinnd
import std.nn

layer Block(x: [N, L, D], memory = nothing; heads: int, hidden: int) -> (y: [N, L, D]) {
    """
    One revision of all positions: self-attention and the transition function (Eqs. 4, 5). With
    `memory` it is the block of the decoder: causal, with attention over the encoder output.
    """
    let decoder = !isnothing(memory)
    y = LayerNorm(x + MultiHeadAttention(x; heads, causal=decoder, use_bias=false), eps=1e-6)
    if decoder {
        y = LayerNorm(y + MultiHeadAttention(y, memory; heads, use_bias=false), eps=1e-6)
    }
    y = LayerNorm(y + MLP(y; hidden, act=ReLU), eps=1e-6)
}

layer Recurrence(x: [N, L, D], memory = nothing; heads: int, hidden: int, steps: int,
                 halting: bool, epsilon: float) -> (y: [N, L, D], ponder: [N, L]) {
    """
    Applies the same block again and again. Every step first adds the sinusoids of the position
    and of the step (Eqs. 6, 7). With `halting` a position stops when its halting probabilities
    add up to more than `1 - epsilon` (paper §2.2); `ponder` counts its steps.
    """
    let revise = Block(; heads, hidden)
    positions = SinusoidalPositions(arange(L + 1, start=1), dim=D)
    if halting {
        current = x
        y = zeros([N, L, D])
        total = zeros([N, L])
        ponder = zeros([N, L])
        step = ones([1])
        while Any(total .< 1 - epsilon), max=steps {
            current = current .+ positions .+ SinusoidalPositions(step, dim=D)
            p = sigmoid(Linear(current, out=1))[:, :, 0]
            running = total .< 1
            halts = running .& (total + p .> 1 - epsilon)
            # the last step of a position gets the rest of its probability
            weight = Where(halts, 1 - total, Where(running, p, 0.0))
            total = Where(halts, 1.0, total + weight)
            ponder = ponder + Where(running, 1.0, 0.0)
            current = revise(current, memory)
            y = Unsqueeze(weight, axis=2) .* current + Unsqueeze(1 - weight, axis=2) .* y
            step = step + 1
        }
    } else {
        for t in 1:steps + 1 {
            x = revise(x .+ positions .+ SinusoidalPositions(const((t,)), dim=D), memory)
        }
        y = x
        ponder = full([N, L], 1.0 * steps)
    }
}

layer Decoder(words: [N, L, D], memory: [N, T, D]; heads: int, hidden: int, steps: int,
              halting: bool, epsilon: float) -> (y: [N, L, D]) {
    """`y[:, t]` predicts word `t` from the words before it: the input is shifted by a zero vector."""
    shifted = Concat(zeros([N, 1, D]), words[:, 0:L - 1]; axis=1)
    (y, _) = Recurrence(shifted, memory; heads, hidden, steps, halting, epsilon)
}

model UniversalTransformer(@dtype(:int64) source: [N, T], @dtype(:int64) target: [N, L];
                           vocab: int = 37000, dim: int = 1024, steps: int = 6, heads: int = 16,
                           hidden: int = 4096, halting: bool = false, epsilon: float = 0.01)
    -> (prob: [N, L, vocab], ponder: [N, T]) {
    """
    The base model for English to German: `prob[:, t]` is the distribution of `target[:, t]` given
    the source and the target words before it (Eq. 8), `ponder` the number of encoder steps of each
    source position.
    """
    param embedding: [vocab, dim]
    let scale = sqrt(dim)
    (memory, ponder) = Recurrence(Gather(embedding, source) * scale; heads, hidden, steps, halting, epsilon)
    y = Decoder(Gather(embedding, target) * scale, memory; heads, hidden, steps, halting, epsilon)
    prob = Softmax(y * embedding')
}

model UniversalTransformerTranslate(@dtype(:int64) source: [N, T]; vocab: int = 37000,
                                    dim: int = 1024, steps: int = 6, heads: int = 16,
                                    hidden: int = 4096, halting: bool = false,
                                    epsilon: float = 0.01, extra: int = 50, pad: int = 0,
                                    eos: int = 1) -> (translation: [N, T + extra]) {
    """Generation with the most probable word in every step until all sentences ended (paper §2.1)."""
    param embedding: [vocab, dim]
    let limit = T + extra
    let scale = sqrt(dim)
    let decoder = Decoder(; heads, hidden, steps, halting, epsilon)
    (memory, _) = Recurrence(Gather(embedding, source) * scale; heads, hidden, steps, halting, epsilon)
    translation = Expand(arange(pad + 1, start=pad), [N, limit])
    ended = full([N], false)
    step = arange(1)
    while !All(ended), max=limit {
        # the causal decoder reads the whole prefix again
        y = Gather(decoder(Gather(embedding, translation) * scale, memory), step[0]; axis=1)
        word = Where(ended, pad, ArgMax(y * embedding', axis=-1))
        translation = Where(arange(limit) .== step, Unsqueeze(word, axis=1), translation)
        ended = ended .| (word .== eos)
        step = step + 1
    }
}
```

- **Fidelity:** faithful: the base model of Table 7 with the equations of the paper; `halting=true`
  adds the dynamic halting of Appendix C to encoder and decoder. 67,268,608 parameters with 37,000
  tokens: 37,888,000 for the embeddings, 12,592,128 for the encoder block and 16,788,480 for the
  decoder block; halting adds 2,050. `dim=512, heads=8, hidden=2048` gives the small model with
  26,294,272. The sizes, the shared embeddings without output bias, the start vector of zeros, `eps`
  1e-6, `epsilon` 0.01 and 12 as usual maximum number of steps with halting are those of
  Tensor2Tensor. That code differs from the paper: by default it normalizes before each function
  instead of after the sum, learns the step embeddings and counts positions from 0. Left out:
  dropout, padding masks, the separable convolutions and the encoding of the bAbI facts.
- **Std ops:** `LayerNorm`, `MultiHeadAttention`, `MLP`, `ReLU`, `SinusoidalPositions`, `arange`,
  `zeros`, `ones`, `Any`, `sigmoid`, `Linear`, `Where`, `Unsqueeze`, `const`, `full`, `Concat`,
  `Gather`, `Softmax`, `Expand`, `All`, `ArgMax`.
- **Local layers:** `Block`, `Recurrence`, `Decoder`. The `let` instance `revise` is what ties the
  weights of the steps.
- **ONNX:** both models export with `sinnd-onnx` (411 and 199 nodes); halting and generation are
  `Loop`s, nested in `UniversalTransformerTranslate` with `halting=true`. With random weights at a
  small size the probabilities agree with a PyTorch transcription of Eqs. 1 to 8 and of the listings
  of Appendix C within 3e-7 for 3 fixed and at most 5 and 12 adaptive steps; the ponder times (2 to
  12) and 45 greedy translations are equal.

## References

- **Paper:** Mostafa Dehghani, Stephan Gouws, Oriol Vinyals, Jakob Uszkoreit, Łukasz Kaiser,
  "Universal Transformers", ICLR 2019. <https://arxiv.org/abs/1807.03819>
- **Code:** Tensor2Tensor, `universal_transformer.py` and `universal_transformer_util.py`
  <https://github.com/tensorflow/tensor2tensor/tree/master/tensor2tensor/models/research>
- **Further reading:** Alex Graves, "Adaptive Computation Time for Recurrent Neural Networks", 2016
  <https://arxiv.org/abs/1603.08983>; Łukasz Kaiser, Ilya Sutskever, "Neural GPUs Learn Algorithms",
  2015 <https://arxiv.org/abs/1511.08228>; Jonas Geiping et al., "Scaling up Test-Time Compute with
  Latent Reasoning: A Recurrent Depth Approach" (Huginn), 2025 <https://arxiv.org/abs/2502.05171>;
  Rui-Jie Zhu et al., "Scaling Latent Reasoning via Looped Language Models" (Ouro), 2025
  <https://arxiv.org/abs/2510.25741>; Nanbeige Lab, "Nanbeige4.2-3B: Unlocking Agentic Capabilities
  in a Compact Model", 2026 <https://arxiv.org/abs/2607.22083>
