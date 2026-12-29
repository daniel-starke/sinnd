---
name: TTT layers
aliases: [Test-Time Training, TTT, TTT-Linear, TTT-MLP]
authors: [Yu Sun, Xinhao Li, Karan Dalal, Jiarui Xu, Arjun Vikram, et al.]
organization: [Stanford University, UC San Diego, UC Berkeley, Meta AI]
published: 2024-07-05
venue: ICML 2025 (Spotlight)
field: sequence
fields: [language]
tags: [test-time-training, fast-weights, meta-learning, linear-attention, gradient-descent, matrix-state, depthwise-convolution, linear-time, language-model, decoder]
parameters:
  TTT-Linear 125M: 110.4M
  TTT-Linear 350M: 337.7M
  TTT-Linear 760M: 733.6M
  TTT-Linear 1.3B: 1.29B
  TTT-MLP 1.3B: 1.31B
license: MIT (PyTorch code)
sinnd: faithful
---

# TTT layers

Test-Time Training (TTT) layers make the recurrent hidden state a small machine-learning model and
the update rule one step of self-supervised gradient descent, so an RNN can carry a more expressive
state with linear cost. In TTT-Linear the state is a linear model per head, in TTT-MLP a network
with two layers. Both are better than Mamba on contexts of 8k and 32k tokens, and their predictions
keep improving up to 32k tokens, while Mamba stops after 16k.

## Purpose and applications

Self-attention uses long contexts well but costs quadratic time and a cache that grows with every
token; recurrent and state space models have a state of fixed size whose capacity limits how well
they can use long contexts. TTT asks what happens if the hidden state is not a vector or matrix
updated by a handcrafted formula, but a model trained by an explicit loss at test time: the outer
loop learns the loss's projections, the initialization of the state and its learning rate together
with the rest of the network, and the inner loop learns the state on each input sequence. The paper
presents the framework, two layers (TTT-Linear and TTT-MLP) and the steps from linear attention to
TTT-Linear. It evaluates language models with 125M to 1.3B parameters on the Pile and on Books3 with
contexts of 1k to 32k tokens.

## Key innovations

- **The state is a model that is trained at test time** (§2.1): the state of the layer is the
  weights `W` of an inner model `f`. Every token takes one step of gradient descent,
  `W_t = W_t-1 - η ∇ℓ(W_t-1; x_t)`, and the output is `f` with the new weights, applied to another
  view of the token. The step itself can be differentiated, so the network around it is trained as
  usual (the outer loop).
- **A learned task for the inner model** (§2.3): the loss `|f(θ_K x; W) - θ_V x|²` asks the inner
  model to map the key of a token to its value, and the output is `f(θ_Q x; W_t)`. The three
  projections are learned in the outer loop, so that solving the inner task helps to predict the
  next token.
- **Mini-batches of tokens** (§2.4): the gradients of 16 tokens are all taken at the weights before
  them, so they can be computed in parallel. This change from one batch over the whole text is the
  largest single step from linear attention to TTT-Linear.
- **Dual form** (§2.5): the outputs of a mini-batch follow from matrix products of keys and queries,
  without storing the weights after every token. Training with it is more than five times faster
  than with the direct form.
- **Relation to attention** (§2.6): with a linear inner model, one batch over the text and `W_0 = 0`
  the layer is linear attention; with a Nadaraya-Watson estimator instead of a trained model it is
  self-attention.

## Architecture

Reference variant: TTT-Linear 1.3B: 24 blocks of width 2,048 with 32 heads of 64 channels.

| Stage | Operation | Output shape |
|---|---|---|
| Input | token ids of the Llama tokenizer, 32,000 tokens | `[N, T]` |
| Embedding | learned 32,000 x 2,048 table, tied with the output layer | `[N, T, 2048]` |
| 24 blocks | RMS norm, causal depthwise convolution over 4 tokens, residual | `[N, T, 2048]` |
| | RMS norm; one projection for queries and keys with a convolution over 4 tokens each, one for values; rotary positions within the mini-batch | `[N, T, 32, 64]` three times |
| | TTT per head: gradient step for key and value, then the inner model applied to the query | `[N, T, 32, 64]`, state `[N, 32, 65, 64]` |
| | layer norm, times `GELU(linear)`, linear 2,048 → 2,048, residual | `[N, T, 2048]` |
| | RMS norm, SwiGLU 2,048 → 5,504 → 2,048, residual | `[N, T, 2048]` |
| Output | RMS norm, product with the transposed token table | `[N, T, 32000]` |

The inner model is `f(x) = x + LN(x W + b)` with one matrix of 64 x 64 per head; in TTT-MLP it is
`x + LN(GELU(x W1 + b1) W2 + b2)` with 256 hidden units. Because of the residual the target of the
norm is `v - k`. The start values of the weights and the scale and shift of the layer norm are
learned and the same for all texts; only the weights and biases change while reading.

The learning rate depends on the token: `η(x) = η_base σ(θ_lr · x) / 64`, with `η_base` 1 for
TTT-Linear and 0.1 for TTT-MLP. The code multiplies the sum of the steps for the first `i` tokens of
a mini-batch by `1 / i` plus a learned offset, not below 0. Within a mini-batch the output of token
`i` therefore uses about the mean of the first `i` steps, and the next mini-batch starts from about
the mean of all 16. The rotary positions restart with every mini-batch.

This structure of blocks, with convolutions before the recurrent layer and a gate after it, is
called the Mamba backbone in the paper. A second one, the Transformer backbone, only replaces
attention by the TTT layer; it is worse for both layers.

## Features

- **State of fixed size:** TTT-Linear 1.3B carries 133,120 numbers per layer, the weights and biases
  of 32 inner models, 12 MiB for all layers in 32 bits. Within a mini-batch the sum of the steps is
  kept as well. TTT-MLP has about 8 times as many.
- **Two ways to run:** the dual form for training and for reading a prompt, one token at a time for
  generation. Both give the same result.
- **Context:** any length; the paper trains and evaluates with 1k to 32k tokens.
- **Checkpoints:** there are no weight files as such, but the authors published the complete
  training states of nine models on Hugging Face, which contain the weights (TTT-Linear and TTT-MLP
  with 125M, 350M, 760M and 1.3B parameters, trained on Books3 or the Pile). They are in the
  streaming format of EasyLM, in 16 bits and without a license.
- **Implementation:** JAX code for training, fused GPU kernels for inference, and a PyTorch file
  meant as a tutorial.

## Compute and data

- **Training data:** the Pile for contexts of 2k and 8k tokens, its subset Books3 for 1k to 32k;
  2.5B tokens for 125M parameters, 7B for 350M, 15B for 760M and 26B for 1.3B (Table 3).
- **Training cost:** in the recipe of Mamba, AdamW with batches of 0.5M tokens. On 256 TPU v5e chips
  an iteration of TTT-Linear with context 2k takes 0.27 s, one of the Transformer 0.30 s; the total
  is not reported.
- **Results:** the paper gives curves, not tables. On the Pile with 2k tokens TTT-Linear, Mamba and
  the Transformer are about equal for the same number of FLOPs; with 8k tokens both TTT layers are
  clearly better than Mamba. On Books3 Mamba is slightly better than TTT-Linear with 2k tokens and
  worse than both TTT layers with 32k. TTT-MLP is better than TTT-Linear at every size, but costs
  more FLOPs.
- **Ablation** (Table 1, 125M parameters): the perplexity falls from 15.91 for linear attention to
  14.05 with layer norm and residual in the inner model, 12.35 with mini-batches, 11.99 with the
  learned learning rate and 11.09 with the Mamba backbone.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| TTT-Linear 125M, 350M, 760M | 2024 | 12, 24 and 24 blocks of width 768, 1,024 and 1,536 with 12, 16 and 16 heads | — |
| TTT-MLP | 2024 | Inner models with two layers and 4 times as many hidden units (second model of the block) | — |
| Transformer backbone | 2024 | TTT layer in the place of attention, without the convolutions and the gate | — |
| Gated DeltaNet | 2024 | Linear inner model, a step per token without layer norm, and a decay of the state | [Gated DeltaNet](gated-deltanet.md) |
| Titans | 2024 | Deep inner model trained with momentum and weight decay, combined with attention | [Titans](titans.md) |
| TTT-E2E | 2025 | A Transformer with a sliding window that goes on training on next-token prediction while it reads | — |

## Lineage

- **Predecessors:** linear attention ([Linear Transformer](linear-transformer.md)), which the
  simplest TTT layer computes, fast weight programmers and DeltaNet
  ([Gated DeltaNet](gated-deltanet.md)), whose state is a linear model trained token by token, and
  earlier work on training at test time. The structure of the blocks comes from [Mamba](mamba.md).
- **Successors:** [Titans](titans.md) (momentum and forgetting) and TTT-E2E.

## Strengths and weaknesses

### Strengths

- Better use of long contexts than Mamba: the average perplexity keeps falling up to the 32k tokens
  tested, as with a Transformer.
- Linear time, and a time per generated token that does not depend on the length of the text.
- The state can be any model; a more expressive one gives lower perplexity.

### Weaknesses

- The gradient steps cost time: TTT-MLP is much slower than its FLOPs suggest, which the authors
  name as the main limitation.
- With short contexts there is no advantage over Mamba or a Transformer.
- Tested up to 1.3B parameters and on perplexity only, without downstream tasks.

## SiNND

```sinnd
import std.nn

layer NormGradient(g: [N, H, 1, K], z: [N, H, 1, K], scale: [H, 1, K]) -> (y: [N, H, 1, K]) {
    """Gradient for the input `z` of a layer norm from the gradient `g` for its output."""
    centered = z .- Mean(z, axes=-1, keepdims=true)
    deviation = sqrt(Mean(centered .* centered, axes=-1, keepdims=true) + 1e-6)
    unit = centered ./ deviation
    u = g .* scale
    along = Mean(u, axes=-1, keepdims=true) .+ unit .* Mean(u .* unit, axes=-1, keepdims=true)
    y = (u - along) ./ deviation
}

layer LinearLearner(q: [N, H, 1, K], k: [N, H, 1, K], v: [N, H, 1, K], change: [N, H, (K + 1) * K],
                    total: [N, H, (K + 1) * K], rate: [N, H, 1], average: [1])
    -> (y: [N, H, 1, K], next_total: [N, H, (K + 1) * K]) {
    """
    Inner model `f(x) = x + LN(x W + b)` of TTT-Linear, one per head. The gradient step for the
    loss `|f(k) - v|² / 2` is added to `total`, the sum of the steps in this mini-batch, and `q` is
    read with the updated weights. `W` and `b` are the learned start plus `change`, the steps of
    all earlier mini-batches; `b` is the last row of the matrix.
    """
    param weight: [H, K, K]
    param bias: [H, 1, K]
    param scale: [H, 1, K]
    param shift: [H, 1, K]
    let norm = LayerNorm(; eps=1e-6, affine=false)
    one = ones([N, H, 1, 1])
    W = Concat(weight, bias, axis=1) .+ Rearrange(change, [N, H, (R, K)], [N, H, R, K])
    z = Concat(k, one, axis=-1) * W
    g = NormGradient(norm(z) .* scale .+ shift - (v - k), z, scale)
    step = Rearrange(Concat(k, one, axis=-1)' * g, [N, H, R, K], [N, H, (R, K)])
    next_total = total + rate .* step
    W = W - Rearrange(average .* next_total, [N, H, (R, K)], [N, H, R, K])
    y = q + norm(Concat(q, one, axis=-1) * W) .* scale .+ shift
}

layer MLPLearner(q: [N, H, 1, K], k: [N, H, 1, K], v: [N, H, 1, K],
                 change: [N, H, (K + 1) * 4K + (4K + 1) * K],
                 total: [N, H, (K + 1) * 4K + (4K + 1) * K], rate: [N, H, 1], average: [1])
    -> (y: [N, H, 1, K], next_total: [N, H, (K + 1) * 4K + (4K + 1) * K]) {
    """
    Inner model `f(x) = x + LN(GELU(x W1 + b1) W2 + b2)` of TTT-MLP with `4K` hidden units; the
    rest is as in `LinearLearner`.
    """
    param weight1: [H, K, 4K]
    param bias1: [H, 1, 4K]
    param weight2: [H, 4K, K]
    param bias2: [H, 1, K]
    param scale: [H, 1, K]
    param shift: [H, 1, K]
    let norm = LayerNorm(; eps=1e-6, affine=false)
    let gelu = GELU(; approximate=:tanh)
    let sizes = ((K + 1) * 4K, (4K + 1) * K)
    one = ones([N, H, 1, 1])
    (change1, change2) = Split(change, sizes, axis=-1)
    W1 = Concat(weight1, bias1, axis=1) .+ Reshape(change1, [N, H, K + 1, 4K])
    W2 = Concat(weight2, bias2, axis=1) .+ Reshape(change2, [N, H, 4K + 1, K])
    a = Concat(k, one, axis=-1) * W1
    h = Concat(gelu(a), one, axis=-1)
    z = h * W2
    g2 = NormGradient(norm(z) .* scale .+ shift - (v - k), z, scale)
    # derivative of the tanh form of GELU
    t = tanh(0.7978846 * (a + 0.044715 * a .* a .* a))
    dt = (1.0 - t .* t) .* (0.7978846 * (1.0 + 3 * 0.044715 * a .* a))
    slope = 0.5 * (1.0 + t + a .* dt)
    g1 = g2 * W2[:, :, 0:4K]' .* slope
    step1 = Reshape(Concat(k, one, axis=-1)' * g1, [N, H, (K + 1) * 4K])
    step2 = Reshape(h' * g2, [N, H, (4K + 1) * K])
    next_total = total + rate .* Concat(step1, step2, axis=-1)
    (total1, total2) = Split(average .* next_total, sizes, axis=-1)
    W1 = W1 - Reshape(total1, [N, H, K + 1, 4K])
    W2 = W2 - Reshape(total2, [N, H, 4K + 1, K])
    h = Concat(gelu(Concat(q, one, axis=-1) * W1), one, axis=-1)
    y = q + norm(h * W2) .* scale .+ shift
}

layer TTTLayer(x: [N, T, D], window: [N, C, D], memory: [N, H, 2, F], start: [1]; learner: layer,
               base_rate: float, batch: int)
    -> (y: [N, T, D], next_window: [N, C, D], next_memory: [N, H, 2, F]) {
    """
    Test-time training layer: the state is an inner model per head, trained while it reads. Every
    token gives a gradient step for mapping its key to its value; the output is the inner model
    applied to the query. The gradients of a mini-batch of `batch` tokens are all taken at the
    weights before it. `memory` holds the changes of the weights by earlier mini-batches and the
    sum of the steps in the current one, `window` the inputs of the convolutions before `x`, and
    `start` is the position of the first token.
    """
    let width = D ÷ H
    param average_offset: [batch]
    shared = Linear(x, out=D, use_bias=false)
    v = Linear(x, out=D, use_bias=false)
    text = Concat(window, shared, axis=1)
    q = Conv(text', out=D, kernel=C + 1, groups=D)'
    k = Conv(text', out=D, kernel=C + 1, groups=D)'
    # rotary positions count within the mini-batch
    index = Mod(start + arange(T), batch)
    (cos_cache, sin_cache) = RotaryCache(Expand(index, [N, T]); dim=width)
    q = RotaryEmbedding(q, cos_cache, sin_cache; heads=H, interleaved=true)
    k = RotaryEmbedding(k, cos_cache, sin_cache; heads=H, interleaved=true)
    rate = base_rate / width * Sigmoid(Linear(x, out=H))
    # the sum over the first tokens of a mini-batch is scaled by about 1 / count
    averages = max(1.0 ./ arange(batch + 1.0, start=1, step=1.0) + average_offset, 0.0)
    change = memory[:, :, 0]
    total = memory[:, :, 1]
    average = Unsqueeze(Gather(averages, index), axis=0)
    index = Unsqueeze(index, axis=0)
    y = scan (q_t, k_t, v_t, rate_t, average_t, index_t) in (q, k, v, rate, average,
                                                             index), axis=1 {
        fresh = index_t .== 0
        change = Where(fresh, change - averages[batch - 1:batch] .* total, change)
        total = Where(fresh, 0.0, total)
        (y_t, total) = learner(Reshape(q_t, [N, H, 1, width]), Reshape(k_t, [N, H, 1, width]),
                               Reshape(v_t, [N, H, 1, width]), change, total,
                               Unsqueeze(rate_t, axis=-1), average_t)
        yield Reshape(y_t, [N, D])
    }
    y = LayerNorm(y; eps=1e-6) .* GELU(Linear(x, out=D, use_bias=false); approximate=:tanh)
    y = Linear(y, out=D, use_bias=false)
    next_window = text[:, T:end]
    next_memory = Stack(change, total, axis=2)
}

layer Decoder(x: [N, T, D], windows: [layers, N, 2, C, D], memories: [layers, N, H, 2, F],
              start: [1]; layers: int, hidden: int, learner: layer, base_rate: float, batch: int)
    -> (y: [N, T, D], next_windows: [layers, N, 2, C, D], next_memories: [layers, N, H, 2, F]) {
    """
    Blocks of the Mamba backbone: a causal depthwise convolution, the TTT layer and SwiGLU, each
    after an RMS norm and added to its input; then the final norm. `start` is the position of the
    first token.
    """
    (new_windows, new_memories) = for i in 0:layers {
        text = Concat(windows[i][:, 0], RMSNorm(x; eps=1e-6), axis=1)
        x = x + Conv(text', out=D, kernel=C + 1, groups=D)'
        (h, window, memory) = TTTLayer(RMSNorm(x; eps=1e-6), windows[i][:, 1], memories[i], start;
                                       learner, base_rate, batch)
        x = x + h
        x = x + GatedMLP(RMSNorm(x; eps=1e-6); hidden)
        yield (Stack(text[:, T:end], window, axis=1), memory)
    }
    y = RMSNorm(x; eps=1e-6)
    next_windows = Stack(new_windows..., axis=0)
    next_memories = Stack(new_memories..., axis=0)
}

model TTTLinear(@dtype(:int64) ids: [N, T]; vocab: int = 32000, dim: int = 2048,
                layers: int = 24, heads: int = 32, hidden: int = 5504, kernel: int = 4,
                base_rate: float = 1.0, batch: int = 16) -> (logits: [N, T, vocab]) {
    """
    TTT-Linear 1.3B. `logits[:, t]` scores the token after `ids[:, t]`. The output layer is the
    token table.

    Args:
        base_rate: largest learning rate of the inner loop.
        batch: tokens per gradient step of the inner loop.
    """
    param words: [vocab, dim]
    let width = dim ÷ heads
    windows = zeros([layers, N, 2, kernel - 1, dim])
    memories = zeros([layers, N, heads, 2, (width + 1) * width])
    (y, _, _) = Decoder(Gather(words, ids), windows, memories, arange(1); layers, hidden,
                        learner=LinearLearner, base_rate, batch)
    logits = y * words'
}

model TTTMLP(@dtype(:int64) ids: [N, T]; vocab: int = 32000, dim: int = 2048, layers: int = 24,
             heads: int = 32, hidden: int = 5504, kernel: int = 4, base_rate: float = 0.1,
             batch: int = 16) -> (logits: [N, T, vocab]) {
    """TTT-MLP 1.3B, whose inner models have two layers."""
    param words: [vocab, dim]
    let width = dim ÷ heads
    windows = zeros([layers, N, 2, kernel - 1, dim])
    memories = zeros([layers, N, heads, 2, (width + 1) * 4width + (4width + 1) * width])
    (y, _, _) = Decoder(Gather(words, ids), windows, memories, arange(1); layers, hidden,
                        learner=MLPLearner, base_rate, batch)
    logits = y * words'
}

model TTTGenerate(@dtype(:int64) prompt: [N, P]; vocab: int = 32000, dim: int = 2048,
                  layers: int = 24, heads: int = 32, hidden: int = 5504, kernel: int = 4,
                  base_rate: float = 1.0, batch: int = 16, max_new: int = 128, eos: int = 2)
    -> (output: [N, P + max_new]) {
    """
    Continues every prompt with the most probable tokens of TTT-Linear until </s> or by `max_new`
    tokens. After the prompt every step reads only the last token, and the inner models go on
    training. The prompts of a batch have the same length.
    """
    param words: [vocab, dim]
    let width = dim ÷ heads
    let decoder = Decoder(; layers, hidden, learner=LinearLearner, base_rate, batch)
    windows = zeros([layers, N, 2, kernel - 1, dim])
    memories = zeros([layers, N, heads, 2, (width + 1) * width])
    (y, windows, memories) = decoder(Gather(words, prompt), windows, memories, arange(1))
    token = ArgMax(y[:, P - 1] * words', axis=-1)
    tokens = Concat(prompt, Expand(arange(eos + 1, start=eos), [N, max_new]), axis=1)
    tokens = Where(arange(P + max_new) .== P, Unsqueeze(token, axis=1), tokens)
    ended = token .== eos
    step = arange(P + 1, start=P)
    while !All(ended), max=max_new - 1 {
        x = Gather(words, Unsqueeze(token, axis=1))
        (y, windows, memories) = decoder(x, windows, memories, step)
        token = Where(ended, eos, ArgMax(y[:, 0] * words', axis=-1))
        step = step + 1
        tokens = Where(arange(P + max_new) .== step, Unsqueeze(token, axis=1), tokens)
        ended = ended .| (token .== eos)
    }
    output = tokens
}
```

- **Fidelity:** faithful to the official JAX code. The block trains the inner models token by token;
  the official code computes the same in the dual form with whole mini-batches. The block therefore
  also takes texts whose length is no multiple of 16. Left out: the Transformer backbone and
  training. The paper describes no generation of text; `TTTGenerate` takes the most probable token.
- **Checked:** with the weights of the published training state of TTT-Linear 125M (Books3, 2k
  tokens) the scores differ by at most 1.2e-5 (range -16 to 18) from a transcription of the official
  dual form, for texts of 1 to 200 tokens, with the same most probable token everywhere.
  `TTTGenerate` gives the same tokens as the dual form run on the whole text again for every token.
  TTT-MLP 125M agrees with its training state to 1.2e-5 as well.
- **Parameters:** 1,285,639,296 for TTT-Linear 1.3B: token table 65,536,000, 24 blocks of 50,837,552
  and the last norm. TTT-Linear with 125M, 350M and 760M has 110,424,144 (as in the training state),
  337,684,224 and 733,608,192, TTT-MLP 114,589,776 to 1,307,856,000.
- **Std ops:** `Mean`, `sqrt`, `LayerNorm`, `ones`, `Concat`, `Rearrange`, `GELU`, `Split`,
  `Reshape`, `tanh`, `Linear`, `Conv`, `Mod`, `arange`, `RotaryCache`, `Expand`, `RotaryEmbedding`,
  `Sigmoid`, `max`, `Unsqueeze`, `Gather`, `Where`, `Stack`, `RMSNorm`, `GatedMLP`, `zeros`,
  `ArgMax`, `All`.
- **Local layers:** `NormGradient` (derivative of the layer norm), `LinearLearner`, `MLPLearner`,
  `TTTLayer` and `Decoder`.
- **ONNX:** all three models export with `sinnd-onnx`: `TTTLinear` has 1,947 nodes with 24 `Scan`
  loops (3,776 with the loop bodies), `TTTMLP` 1,947 (4,928) and `TTTGenerate` 1,976 (7,505). The
  weights of the 1.3B models exceed the 2 GiB of a protobuf file and need `--external-data`.

## References

- **Paper:** Yu Sun, Xinhao Li, Karan Dalal, Jiarui Xu, Arjun Vikram, Genghan Zhang, et al.,
  "Learning to (Learn at Test Time): RNNs with Expressive Hidden States", ICML 2025.
  <https://arxiv.org/abs/2407.04620>
- **Code:** JAX <https://github.com/test-time-training/ttt-lm-jax>, PyTorch
  <https://github.com/test-time-training/ttt-lm-pytorch> (MIT), kernels
  <https://github.com/test-time-training/ttt-lm-kernels>
- **Reference implementation:** the official code; training states with the weights
  <https://huggingface.co/Test-Time-Training>
- **Further reading:** Arnuv Tandon, Karan Dalal, Xinhao Li, et al., "End-to-End Test-Time Training
  for Long Context", 2025. <https://arxiv.org/abs/2512.23675>
