---
name: Griffin
aliases: [Hawk, RecurrentGemma, RG-LRU]
authors: [Soham De, Samuel L. Smith, Anushan Fernando, Aleksandar Botev, George Cristian-Muraru, et al.]
organization: [Google DeepMind]
published: 2024-02-29
field: sequence
fields: [language]
tags: [linear-rnn, gated-linear-recurrence, rg-lru, local-attention, sliding-window-attention, multi-query-attention, hybrid, causal-convolution, gated-mlp, rotary-embedding, linear-time, language-model, decoder, open-weights]
parameters:
  Hawk-3B: 3B
  Hawk-7B: 7B
  Griffin-7B: 7B
  Griffin-14B: 14B
  RecurrentGemma-2B: 2.68B
  RecurrentGemma-9B: 8.58B
license: Apache-2.0 (code), Gemma Terms of Use (weights of RecurrentGemma)
sinnd: faithful
---

# Griffin

Griffin is a hybrid decoder architecture that interleaves Real-Gated Linear Recurrent Unit (RG-LRU)
blocks with local sliding-window attention; Hawk is the same model with only recurrent blocks, and
RecurrentGemma is Google DeepMind's open-weights language-model family built on the Griffin
architecture. Two recurrent blocks carry information over long distances in a state of fixed size,
and every third block sees the recent tokens exactly. Up to 14B parameters this matches strong
Transformers, while the memory for decoding does not grow with the text.

## Purpose and applications

The global attention of a Transformer is quadratic in the length of the text and its key-value cache
grows with every generated token. Recurrent models avoid the cache, but they had been hard to train
at scale and are weak at copying and retrieval. Griffin combines both: its recurrent layer, the
RG-LRU, is a diagonal linear recurrence whose gates depend on the input only, and every third block
has local attention, so that recent tokens are recalled exactly. The paper scales the models from
100M to 14B parameters, matches Llama 2 with roughly seven times fewer training tokens and predicts
well on texts at least four times longer than those of the training. The RecurrentGemma models bring
the design to open 2B and 9B models, meant for long texts and for devices with little memory.

## Key innovations

- **Real-gated linear recurrent unit (RG-LRU)** (§2.4): two gates, `i_t = σ(W_x x_t + b_x)` and
  `r_t = σ(W_a x_t + b_a)`, depend on the input only. The decay of a channel is `a_t = a^(8 r_t)`
  with a learned `a = σ(Λ)` between 0 and 1, and the recurrence is
  `h_t = a_t h_t-1 + √(1 - a_t²) (i_t x_t)`. With `r_t = 0` the state stays as it is and the input
  is ignored, with `r_t = 1` the layer is an ordinary linear recurrence; it never clears the state
  completely. Unlike the [Linear Recurrent Unit](linear-recurrent-unit.md) it needs no complex
  numbers.
- **Recurrent block** (Figure 2c): a depthwise convolution over four tokens and the RG-LRU,
  multiplied by a GELU branch, take the place of attention. The form is similar to that of the gated
  state space model GSS and of [Mamba](mamba.md).
- **Two recurrent blocks for one with local attention** (§3): the recurrent layers carry information
  across the whole text, the attention models the recent past. Both keep a state of fixed size.
- **Block-diagonal gates** (§4.1): the matrices of the two gates consist of 16 blocks (as many as
  attention heads in RecurrentGemma), so that a recurrent layer can be split over devices without
  additional communication, like a feed-forward network. A linear scan written for the TPU trains
  the recurrence about as fast as a Transformer.

## Architecture

Reference variant: RecurrentGemma-2B, 26 blocks of width 2,560 with 10 heads of 256 channels. The
blocks 3, 6, ..., 24 have local attention, the other 18 are recurrent.

| Stage | Operation | Output shape |
|---|---|---|
| Input | token ids of the Gemma tokenizer, 256,000 tokens | `[N, T]` |
| Embedding | learned 256,000 x 2,560 table, tied with the output layer; times √2,560 | `[N, T, 2560]` |
| 18 recurrent blocks | RMS norm; one linear branch with GELU; a second one through a causal depthwise convolution over 4 tokens and the RG-LRU | `[N, T, 2560]` twice, state `[N, 2560]` |
| | product of the branches, linear, residual | `[N, T, 2560]` |
| 8 blocks with attention | RMS norm; 10 queries, one key and one value of 256 channels per token; attention to the token itself and the 2,048 before it, linear, residual | `[N, T, 2560]` |
| every block | RMS norm; GeGLU 2,560 → 7,680 → 2,560, residual | `[N, T, 2560]` |
| Output | RMS norm, product with the transposed token table, `30 tanh(x / 30)` | `[N, T, 256000]` |

The RG-LRU computes the decay from its logarithm, `log a_t = 8 r_t log a`, and stores `-Λ`, so that
`log a = -softplus(-Λ)`. The first token of a text is not scaled by the root; it enters the state as
`i_0 x_0`. Rotary positions turn the first half of the channels of every query and key. All linear
layers have biases except the queries, keys and values.

**Griffin and Hawk of the paper** use the same blocks with a recurrence about 4/3 as wide as the
model, heads of 128 channels, a window of 1,024 tokens, and neither the factor at the input nor the
limit of the scores. Griffin-7B has 32 blocks of width 4,096, a recurrence of 5,632 channels and 32
heads. In Hawk all blocks are recurrent. The factor 4/3 gives a recurrent block about as many
parameters as multi-head attention.

## Features

- **State of fixed size:** RecurrentGemma-2B keeps 10,240 numbers in each of the 18 recurrent blocks
  (the state and three inputs of the convolution) and up to 1,048,576 in each of the 8 blocks with
  attention, together 8.6M numbers, 17 MB in 16 bits, however long the text is.
- **Context:** RecurrentGemma is trained on sequences of 8,192 tokens and can generate texts of any
  length.
- **Checkpoints:** RecurrentGemma 2B and 9B, pre-trained and instruction-tuned, behind a
  click-through license on Hugging Face and on Kaggle. No weights of the paper's Griffin and Hawk
  were released.
- **Implementation:** the official repository has a Flax version with the fast scan for TPUs and a
  reference version in PyTorch; Hugging Face `transformers` has `RecurrentGemmaForCausalLM`.

## Compute and data

- **Training data:** the models of the paper are trained on MassiveText with sequences of 2,048
  tokens: 1.9B tokens at 100M parameters up to 300B at 14B for the scaling curves, and 300B tokens
  at 1B, 3B, 7B and 14B for the comparison on tasks. RecurrentGemma uses the data of
  [Gemma](gemma.md), mostly English web pages, mathematics and code, 2T tokens.
- **Training cost:** not reported. The paper trains on TPU-v3 with AdamW and 16-bit floats; its own
  scan kernel is almost three times faster than the one of JAX and saves 10 to 20% per step of Hawk.
- **Results of the paper** (Table 1, average of six tasks after 300B tokens): Hawk 53.6 at 1B, 59.5
  at 3B and 63.8 at 7B; Griffin 57.2, 60.7 and 65.8, and 69.5 at 14B. The authors' Transformer has
  54.4 at 1B, 59.0 at 3B and 64.2 at 6B. Mamba-3B has 58.5 after 600B tokens, Llama 2 65.3 at 7B and
  69.3 at 13B after 2T tokens. Griffin-14B reaches 49.5 on MMLU.
- **Speed:** at 1B parameters and texts of 4,096 generated tokens, Griffin decodes 6.6 times and
  Hawk 14.8 times as many tokens per second as the Transformer (Figure 1b).
- **Results of RecurrentGemma** (average of 18 benchmarks): 44.6 at 2B against 45.0 for Gemma-2B,
  which had 3T training tokens, and 56.1 at 9B against 56.9 for Gemma-7B with 6T. MMLU 38.4 against
  42.3 and 60.5 against 64.3. People prefer the answers of the instruction-tuned 2B model to those
  of Mistral 7B v0.2 in 43.7% of the cases, those of the 9B model in 59.3%.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Hawk | 2024 | Only recurrent blocks | — |
| Griffin 100M to 14B | 2024 | Sizes of the paper; 14B has 40 blocks of width 5,120, a recurrence of 8,192 channels and 40 heads | — |
| CG-LRU | 2024 | RG-LRU with complex numbers (Appendix B of the paper); no benefit for language | — |
| RecurrentGemma-9B | 2024 | 38 blocks of width 4,096, 16 heads, feed-forward network of 12,288 channels; 8.58B parameters | — |
| RecurrentGemma 2B IT, 9B IT | 2024 | Fine-tuned for instructions and dialogue in the format of Gemma | — |

## Lineage

- **Predecessors:** [Linear Recurrent Unit](linear-recurrent-unit.md) (diagonal linear recurrence,
  start values and the factor `√(1 - a²)`), [Mamba](mamba.md) and GSS (form of the recurrent block),
  [H3](h3.md) (the short convolution), [Longformer](longformer.md) (sliding window) and
  [Gemma](gemma.md) (data, tokenizer and fine-tuning of RecurrentGemma).
- **Successors:** RecurrentGemma. Other hybrids of recurrence and attention are [Jamba](jamba.md),
  [Hymba](hymba.md) and [Nemotron-H](nemotron-h.md), which use Mamba layers.

## Strengths and weaknesses

### Strengths

- Griffin-7B and 14B match Llama 2 7B and 13B on the average of six tasks with about a seventh of
  the training tokens, and beat the authors' own Transformer trained on the same data.
- Memory and time per generated token do not grow with the text, which allows large batches and long
  outputs.
- Extrapolates to texts at least four times longer than in training, which the Transformers of the
  paper do not.
- Hawk and Griffin learn the synthetic tasks selective copying and induction heads perfectly and
  generalize to much longer sequences on the latter.

### Weaknesses

- Behind Transformers when a pre-trained model has to look up facts in the text: Hawk fails at
  finding a number in a long phone book, and Griffin gets worse once the book is longer than its
  window of 1,024 tokens.
- RecurrentGemma is weaker than Gemma on MMLU, mathematics and code, though it had fewer training
  tokens.
- The keys and values of the window make up almost all of the state.
- The recurrence is limited by memory bandwidth, and fast training needs a special kernel; the
  authors expect lower speed with PyTorch and on GPUs.

## SiNND

```sinnd
import std.nn

layer BlockDiagonalLinear(x: [N, T, W]; blocks: int) -> (y: [N, T, W]) {
    """
    Linear layer whose matrix consists of `blocks` square matrices on the diagonal: every block of
    channels is mapped on its own.
    """
    let size = W ÷ blocks
    param weight: [blocks, size, size]
    param bias: [W]
    u = Rearrange(x, [N, T, (blocks, size)], [blocks, (N, T), size]) * weight
    y = Rearrange(u, [blocks, (N, T), size], [N, T, (blocks, size)]) .+ bias
}

layer RGLRU(x: [N, T, W], h: [N, W], @dtype(:float32) start: [1]; blocks: int)
    -> (y: [N, T, W], last: [N, W]) {
    """
    Real-gated linear recurrent unit (paper §2.4): `h_t = a_t h_t-1 + √(1 - a_t²) (i_t x_t)` with
    the input gate `i_t` and the decay `a_t = a^(8 r_t)`, where `r_t` is the recurrence gate and
    `a` a learned number between 0 and 1 per channel. No gate reads the state. The decay is
    computed from its logarithm: `log a = -softplus(rate)`. `h` is the state before `x`, whose
    first token has the position `start`; the first token of a text is not scaled by the root.
    """
    param rate: [W]
    input_gate = Sigmoid(BlockDiagonalLinear(x; blocks))
    recurrence_gate = Sigmoid(BlockDiagonalLinear(x; blocks))
    log_decay = -8.0 * recurrence_gate .* Softplus(rate)
    first = Unsqueeze(start + arange(T, step=1.0), axis=1) .== 0.0
    scale = Where(first, 1.0, sqrt(1.0 - exp(2.0 * log_decay)))
    y = scan (u, decay) in (scale .* input_gate .* x, exp(log_decay)), axis=1 {
        h = decay .* h + u
        yield h
    }
    last = h
}

layer RecurrentBlock(x: [N, T, D], memory: [N, K, W], @dtype(:float32) start: [1]; blocks: int)
    -> (y: [N, T, D], next_memory: [N, K, W]) {
    """
    Recurrent block (paper Figure 2c): a depthwise convolution over `K` steps and the RG-LRU,
    multiplied by a GELU branch. `memory` holds the inputs of the convolution in the `K - 1` steps
    before `x` and, as its last row, the state of the RG-LRU.
    """
    gate = GELU(Linear(x, out=W); approximate=:tanh)
    text = Concat(memory[:, 0:K - 1], Linear(x, out=W), axis=1)
    u = Conv(text', out=W, kernel=K, groups=W)'
    (u, h) = RGLRU(u, memory[:, K - 1], start; blocks)
    y = Linear(u .* gate, out=D)
    next_memory = Concat(text[:, T:end], Unsqueeze(h, axis=1), axis=1)
}

layer LocalAttention(x: [N, T, D], cache: [N, S, E], @dtype(:float32) start: [1]; heads: int)
    -> (y: [N, T, D], next_cache: [N, S, E]) {
    """
    Multi-query attention of every token to itself and the `S` tokens before it: all `heads` share
    one key and one value. Rotary positions turn the first half of the channels of a head. `cache`
    holds the keys and values of the `S` tokens before `x`, whose first token has the position
    `start`; entries before the start of the text are not read.
    """
    let head_dim = D ÷ heads
    at = start + arange(T, step=1.0)
    from = start - S + arange(S + T, step=1.0)
    (cos_cache, sin_cache) = RotaryCache(Expand(at, [N, T]); dim=head_dim ÷ 2)
    q = Linear(x, out=D, use_bias=false)
    k = Linear(x, out=head_dim, use_bias=false)
    v = Linear(x, out=head_dim, use_bias=false)
    q = RotaryEmbedding(q, cos_cache, sin_cache; heads, dim=head_dim ÷ 2)
    k = RotaryEmbedding(k, cos_cache, sin_cache; heads=1, dim=head_dim ÷ 2)
    text = Concat(cache, Concat(k, v, axis=-1), axis=1)
    (k, v) = Split(text, (head_dim, head_dim), axis=-1)
    distance = Unsqueeze(at, axis=1) .- from
    visible = (distance .>= 0.0) .& (distance .<= S) .& (from .>= 0.0)
    mask = Where(visible, 0.0, -inf)
    y = Linear(ScaledDotProductAttention(q, k, v, mask; heads, kv_heads=1), out=D)
    next_cache = text[:, T:end]
}

layer Decoder(x: [N, T, D], states: [R, N, K, W], caches: [A, N, S, E],
              @dtype(:float32) start: [1]; heads: int, hidden: int, eps: float)
    -> (y: [N, T, D], next_states: [R, N, K, W], next_caches: [A, N, S, E]) {
    """
    Residual blocks (paper Figure 2a) and the final norm. Every third block has local attention,
    the others are recurrent; a GeGLU network follows in each. `start` is the position of the
    first token. Every block takes the first state of its kind and appends the new one.
    """
    for i in 0:R + A {
        h = RMSNorm(x; eps)
        if i % 3 == 2 {
            (h, next) = LocalAttention(h, caches[0], start; heads)
            caches = Concat(caches[1:end], Unsqueeze(next, axis=0), axis=0)
        } else {
            (h, next) = RecurrentBlock(h, states[0], start; blocks=heads)
            states = Concat(states[1:end], Unsqueeze(next, axis=0), axis=0)
        }
        x = x + h
        x = x + GatedMLP(RMSNorm(x; eps); hidden, act=GELU(; approximate=:tanh), use_bias=true)
    }
    y = RMSNorm(x; eps)
    next_states = states
    next_caches = caches
}

layer EmptyStates(ids: [N, T]; layers: int, width: int, kernel: int, window: int, head_dim: int)
    -> (states: [layers - layers ÷ 3, N, kernel, width],
        caches: [layers ÷ 3, N, window, 2 * head_dim]) {
    """The states of `Decoder` before the first token."""
    states = zeros([layers - layers ÷ 3, N, kernel, width])
    caches = zeros([layers ÷ 3, N, window, 2 * head_dim])
}

model Griffin(@dtype(:int64) ids: [N, T]; vocab: int = 256000, dim: int = 4096, layers: int = 32,
              heads: int = 32, width: int = 5632, hidden: int = 12288, window: int = 1024,
              kernel: int = 4, eps: float = 1e-6) -> (logits: [N, T, vocab]) {
    """
    Griffin-7B of the paper. `logits[:, t]` scores the token after `ids[:, t]`. The output layer
    is the token table.

    Args:
        heads: heads of the attention and blocks of the gate matrices.
        width: channels of the recurrence.
        window: how many tokens before the current one the attention sees.
    """
    param words: [vocab, dim]
    (states, caches) = EmptyStates(ids; layers, width, kernel, window, head_dim=dim ÷ heads)
    (y, _, _) = Decoder(Gather(words, ids), states, caches, zeros([1]); heads, hidden, eps)
    logits = y * words'
}

model RecurrentGemma(@dtype(:int64) ids: [N, T]; vocab: int = 256000, dim: int = 2560,
                     layers: int = 26, heads: int = 10, width: int = 2560, hidden: int = 7680,
                     window: int = 2048, kernel: int = 4, scale: float = 50.5, cap: float = 30.0,
                     eps: float = 1e-6) -> (logits: [N, T, vocab]) {
    """
    RecurrentGemma-2B: Griffin with scaled token vectors and logits limited to `cap`.

    Args:
        scale: factor of the token vectors, `√dim` rounded to bfloat16 as in the official code.
    """
    param words: [vocab, dim]
    (states, caches) = EmptyStates(ids; layers, width, kernel, window, head_dim=dim ÷ heads)
    (y, _, _) = Decoder(scale * Gather(words, ids), states, caches, zeros([1]); heads, hidden, eps)
    logits = cap * tanh(y * words' / cap)
}

model RecurrentGemmaGenerate(@dtype(:int64) prompt: [N, P]; vocab: int = 256000, dim: int = 2560,
                             layers: int = 26, heads: int = 10, width: int = 2560,
                             hidden: int = 7680, window: int = 2048, kernel: int = 4,
                             scale: float = 50.5, eps: float = 1e-6, max_new: int = 128,
                             eos: int = 1) -> (output: [N, P + max_new]) {
    """
    Continues every prompt with the most probable tokens until <eos> or by `max_new` tokens. After
    the prompt every step reads only the last token and the states, whose size does not depend on
    the length of the text. The prompts of a batch have the same length.
    """
    param words: [vocab, dim]
    let decoder = Decoder(; heads, hidden, eps)
    (states, caches) = EmptyStates(prompt; layers, width, kernel, window, head_dim=dim ÷ heads)
    (y, states, caches) = decoder(scale * Gather(words, prompt), states, caches, zeros([1]))
    token = ArgMax(y[:, P - 1] * words', axis=-1)
    tokens = Concat(prompt, Expand(arange(eos + 1, start=eos), [N, max_new]), axis=1)
    tokens = Where(arange(P + max_new) .== P, Unsqueeze(token, axis=1), tokens)
    ended = token .== eos
    step = arange(P + 1.0, start=P, step=1.0)
    while !All(ended), max=max_new - 1 {
        x = scale * Gather(words, Unsqueeze(token, axis=1))
        (y, states, caches) = decoder(x, states, caches, step)
        token = Where(ended, eos, ArgMax(y[:, 0] * words', axis=-1))
        step = step + 1.0
        tokens = Where(arange(P + max_new, step=1.0) .== step, Unsqueeze(token, axis=1), tokens)
        ended = ended .| (token .== eos)
    }
    output = tokens
}
```

- **Fidelity:** `RecurrentGemma` is faithful to the official code, `Griffin` to its preset of the 7B
  model of the paper, whose vocabulary is not given (256,000 is the default of the code). A
  `Decoder` without the rows of `caches` and `i % 3` is Hawk. Left out: several texts in one
  sequence, prompts of different lengths in one batch, and drawing random tokens (the official
  sampler takes the most probable one by default).
- **Checked:** against a transcription of the official PyTorch code with random weights at two small
  sizes, texts up to 13 times as long as the window: the scores differ by at most 3.6e-6 (range -4
  to 5). Hugging Face `transformers` agrees as well when its window is set one larger, since it
  counts the token itself. `RecurrentGemmaGenerate` gives the same tokens as the official forward
  pass over the whole text for every token. The released weights need a license agreement and were
  not run.
- **Parameters:** 2,682,862,080 for RecurrentGemma-2B, as in the report (2.68B): token table
  655,360,000, 18 recurrent blocks of 80,005,120, 8 blocks with attention of 73,425,920 and the last
  norm. The 9B model has 8,579,977,216 and Griffin-7B with this vocabulary 7,795,144,704.
- **Norms:** the checkpoints store the scale of every RMS norm minus 1.
- **Std ops:** `Rearrange`, `Sigmoid`, `Softplus`, `Unsqueeze`, `arange`, `Where`, `sqrt`, `exp`,
  `GELU`, `Linear`, `Concat`, `Conv`, `RotaryCache`, `Expand`, `RotaryEmbedding`, `Split`,
  `ScaledDotProductAttention`, `RMSNorm`, `GatedMLP`, `zeros`, `Gather`, `tanh`, `ArgMax`, `All`.
- **Local layers:** `BlockDiagonalLinear`, `RGLRU`, `RecurrentBlock`, `LocalAttention` (its cache
  replaces the option `window` of std), `Decoder` and `EmptyStates`.
- **ONNX:** all three models export with `sinnd-onnx`: `RecurrentGemma` has 1,665 nodes with 18
  `Scan` loops (1,719 with the loop bodies), `Griffin` 2,031 and `RecurrentGemmaGenerate` 1,693
  (3,387). The weights exceed the 2 GiB of a protobuf file and need `--external-data`.

## References

- **Paper:** Soham De, Samuel L. Smith, Anushan Fernando, Aleksandar Botev, George Cristian-Muraru,
  Albert Gu, et al., "Griffin: Mixing Gated Linear Recurrences with Local Attention for Efficient
  Language Models", 2024. <https://arxiv.org/abs/2402.19427>
- **Code:** <https://github.com/google-deepmind/recurrentgemma> (Apache-2.0)
- **Reference implementation:** Hugging Face `transformers` (`RecurrentGemmaForCausalLM`), weights
  <https://huggingface.co/google/recurrentgemma-2b>
- **Further reading:** Aleksandar Botev, Soham De, Samuel L. Smith, et al., "RecurrentGemma: Moving
  Past Transformers for Efficient Open Language Models", 2024. <https://arxiv.org/abs/2404.07839>
