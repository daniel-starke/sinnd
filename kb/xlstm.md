---
name: xLSTM
aliases: [Extended Long Short-Term Memory, xLSTM 7B, xLSTM Large]
authors: [Maximilian Beck, Korbinian Pöppel, Markus Spanring, Andreas Auer, Oleksandra Prudnikova, et al.]
organization: [NXAI GmbH, Johannes Kepler University Linz]
published: 2024-05-07
venue: NeurIPS 2024
field: sequence
fields: [language]
tags: [linear-rnn, lstm, exponential-gating, matrix-memory, mlstm, slstm, memory-mixing, stabilized-recurrence, constant-memory, linear-time, language-model, decoder, open-weights]
parameters:
  xLSTM-7B: 6.87B
  xLSTM[1:0] 1.3B: 1.42B
  xLSTM[1:0] 350M: 409M
  xLSTM[1:0] 125M: 164M
license: Apache-2.0 (code), NXAI Community License (weights)
sinnd: faithful
---

# xLSTM

xLSTM extends the Long Short-Term Memory cell with exponential gating, normalization and
stabilization, and introduces two cells: sLSTM with a scalar memory and new memory mixing, and mLSTM
with a matrix memory and covariance update rule that trains in parallel. The xLSTM 7B technical
report scales the mLSTM-only branch to an open 6.87B-parameter decoder with an optimized
post-up-projection block, linear-time inference and a fixed-size recurrent state.

## Purpose and applications

Vanilla LSTMs lose long-range information as gates saturate and cannot train in parallel across
time, while Transformers train in parallel but attend over the full context with quadratic cost and
a key-value cache that grows with every generated token. xLSTM asks how far LSTMs scale when given
exponential gates with a normalizer and a max-state stabilizer, plus two memory structures: sLSTM
keeps the scalar cell and hidden-to-hidden memory mixing, which supports state tracking and
formal-language tasks such as parity, while mLSTM replaces the scalar with a matrix updated by an
outer product and drops memory mixing, which makes the recurrence linear, so that all steps can be
computed in parallel. The released xLSTM 7B model applies the mLSTM branch to language modeling with
constant-size state and fast prefill and decoding, targeting local and edge inference,
test-time-compute settings and long-context serving. The 7B report lists vision, robotics, molecular
biology and time series as further uses of xLSTM.

## Key innovations

- **Exponential gating with normalizer and stabilization**: the input gate is `exp(i_tilde)`, the
  forget gate is sigmoid or `exp(f_tilde)`, a normalizer state `n_t` divides the cell retrieval and
  a max state `m_t = max(log f_t + m_t-1, log i_t)` rescales both gates to `exp(log gate - m_t)`.
  The rescaling leaves the network output and the loss gradients unchanged while preventing overflow
  (Section 2.2, Equations 8-17, Appendix A.2).
- **sLSTM**: the scalar LSTM cell with exponential gating, a normalizer state, an optional causal
  convolution of width 4 and new memory mixing. Hidden-to-hidden recurrent connections mix cells
  within a head, but heads are independent; each gate and the cell input use a block-diagonal linear
  layer with one block per head (Section 2.2, Appendix A.4, Figure 10).
- **mLSTM**: the scalar cell becomes a matrix `C` with the covariance update
  `C_t = f_t C_t-1 + i_t v_t k_t^T`, a normalizer `n_t = f_t n_t-1 + i_t k_t`, and retrieval
  `h_t = o_t (C_t q_t) / max(|n_t^T q_t|, 1)` with the key scaled by `1/sqrt(d)` (Equations 18-27).
  Because there is no memory mixing, the recurrence is linear and can be evaluated in chunks in
  parallel during training and step by step during generation (Appendix A.3).
- **xLSTM blocks and ratios**: residual blocks come in a post-up-projection form for sLSTM
  (pre-LayerNorm, block-diagonal gates, GroupNorm, GeLU gated MLP with projection factor 4/3) and a
  pre-up-projection form for mLSTM (projection factor 2, causal Conv4, learnable skip,
  block-diagonal q/k/v, head-wise GroupNorm, output gate, down-projection). Stacks mix them as
  `xLSTM[a:b]` with `a` mLSTM blocks for every `b` sLSTM blocks (Section 2.4, Figures 3, 10, 11).
- **xLSTM 7B optimized block**: the mLSTM runs in the embedding dimension inside a Transformer-like
  post-up-projection residual block with a bias-free SwiGLU MLP (projection factor 2.667 rounded to
  64). Channel-wise convolutions, learnable skips, block-diagonal projections and the concatenated
  gate projections are dropped; dense q/k/v/output projections and independent per-head input and
  forget gates remain, with gate soft-capping `15 tanh(x / 15)`, negative input gate bias
  initialization `-10`, pre-RMSNorm, head-wise LayerNorm and a final logit soft cap of
  `30 tanh(x / 30)` (Sections 3.1-3.2, Figure 8). Training is 2.6 to 3.6 times faster than with the
  first architecture (Table 2) and stays stable at 7B parameters.

## Architecture

**xLSTM 7B**, the released model: 32 equal blocks of width 4,096 with mLSTM only.

| Stage | Operation | Output shape |
|---|---|---|
| Input | token ids of the GPT-NeoX tokenizer, 50,257 tokens; a text starts with `<\|endoftext\|>` | `[N, T]` |
| Embedding | learned table with 50,304 rows, not shared with the output | `[N, T, 4096]` |
| 32 blocks | RMS norm; queries and keys 4,096 → 2,048 each, values and output gate 4,096 → 4,096 each | `[N, T, 8, 256]` twice, `[N, T, 8, 512]`, `[N, T, 4096]` |
| | input and forget gate 4,096 → 8 each, limited to ±15 by `15 tanh(x / 15)` | `[N, T, 8]` each |
| | matrix memory | `[N, T, 8, 512]`, state `[N, 8, 256, 512]`, `[N, 8, 256]`, `[N, 8]` |
| | layer norm per head, times `sigmoid(output gate)`, linear 4,096 → 4,096, residual | `[N, T, 4096]` |
| | RMS norm; SwiGLU 4,096 → 10,944 → 4,096, residual | `[N, T, 4096]` |
| Output | RMS norm, linear 4,096 → 50,304, limited to ±30 | `[N, T, 50304]` |

Only the input and forget gates have biases. The memory of a head is a matrix `C`, a normalizer `n`
and the logarithm `m` of the largest weight so far; with the forget gate `f` and the input gate `i`
before their activations:

- `m_t = max(log sigmoid(f) + m_t-1, i)`, and from it the two factors
  `exp(log sigmoid(f) + m_t-1 - m_t)` and `exp(i - m_t)`, which are at most 1;
- `C_t` and `n_t` are the old values times the first factor plus `k vᵀ` or `k` times the second;
- the output is `C_tᵀ q / max(|n_tᵀ q|, exp(-m_t))`, with `q` divided by `√256`.

**The first paper** builds language models of two kinds of blocks, written `xLSTM[a:b]` for `a`
mLSTM and `b` sLSTM blocks. The size called 125M has 24 blocks of width 768 and 4 heads; xLSTM[7:1]
has sLSTM in blocks 3 and 20 (from 0).

- An **mLSTM block** projects its input to 1,536 channels twice. One half passes a causal
  convolution with kernel 4 and SiLU, which gives queries and keys; values skip the convolution.
  These three projections are block-diagonal with blocks of 4 channels. The gates depend on queries,
  keys and values together. The convolution is added to the output with a learned factor per
  channel, the other half is the output gate (SiLU), and a projection returns to 768 channels.
- An **sLSTM block** keeps the width. Input and forget gate see the convolution, cell input and
  output gate do not, and all four also get the last output of the same head through a matrix. A
  gated feed-forward network with GELU and 1,024 channels follows.

## Features

- **Context:** trained on sequences of 8,192 tokens; a variant (xLSTM 7B LCTX) ends its training
  with 32,768 tokens and is tested with up to 131,072. There are no positional embeddings.
- **Fixed decoding state:** the matrices `C` of all 32 blocks hold 33.6 million values, 134.2 MB in
  32 bits, as much as the key-value cache of 128 tokens in a Transformer of this size; `n` and `m`
  add 0.26 MB.
- **Implementation:** training and reading a prompt use a chunkwise parallel form, generation the
  recurrence, both with Triton kernels from the package `mlstm_kernels`; Hugging Face `transformers`
  has a version in plain PyTorch.
- **Released weights:** `NX-AI/xLSTM-7b`, a base model under the NXAI Community License, which has
  conditions for commercial use. The code is Apache-2.0. There are no weights of the first paper's
  models.

## Compute and data

- **Training data:** xLSTM 7B is pre-trained for 550K steps with batch size 512 and context length
  8,192, about 2.3T tokens. The first 500K steps use DCLM only; the 50K-step second stage mixes DCLM
  40%, FineWeb-Edu 15%, Cosmopedia 10%, ProofPile-2 15%, TheStack 15% and supervised Q&A data 5%.
  The LCTX cool-down keeps the token count and step count but lowers batch size to 128, raises
  context to 32K and replaces a large part of DCLM with long-context collections. The original xLSTM
  paper trains 125M-1.3B models on 15B and 300B SlimPajama tokens at context 2,048 using the GPT-2
  tokenizer.
- **Training cost:** xLSTM 7B uses 128 NVIDIA H100 GPUs with FSDP and activation checkpointing,
  AdamW with peak learning rate `5e-4`, betas `(0.99, 0.95)`, epsilon `1e-8`, weight decay 0.1 and
  gradient clipping norm 0.5, batch ramp 128/256/512 over the first 4,000 steps, linear warm-up
  3,000 steps, exponential decay over 540K steps and linear cool-down 7,000 steps. The new block
  trains 2.97, 3.64, 3.50 and 2.64 times faster than the first one at 160M, 400M, 1.4B and 7B
  parameters (Table 2).
- **Results:** in the original paper's 15B-token SlimPajama comparison, xLSTM[1:0] (409M, 13.43
  validation perplexity) and xLSTM[7:1] (408M, 13.48) beat Llama (407M, 14.25) and Mamba (423M,
  13.70) (Table 1); after 300B tokens the 1.3B xLSTM[1:0] reaches a perplexity of 8.89 against 9.14
  for Mamba and 9.44 for Llama (Table 3), and at 16K context the 1.3B models trained on 2K tokens
  reach 9.01 (xLSTM[1:0]) and 8.92 (xLSTM[7:1]) against Mamba 14.00 and Llama 337.83 (Figure 7).
  xLSTM has the best Long Range Arena average rank (1.6 against Mamba 2.2 and RWKV-4 3.0; Retrieval
  0.906, ListOps 0.411, Pathfinder 0.919, G-Image 0.695, RGB-Image 0.761). xLSTM 7B reaches 0.260 on
  Open LLM Leaderboard v2 (BBH 0.381, MMLU-Pro 0.242, MATH 0.036, MUSR 0.379, GPQA 0.280, IFEval
  0.244) and 0.613 on Leaderboard v1 (ARC-C 0.574, MMLU 0.578, HellaSwag 0.714, WinoGrande 0.738,
  TruthfulQA 0.419, OpenBookQA 0.448, PIQA 0.819); xLSTM 7B LCTX reaches 20% average accuracy on
  RULER at 131K context. On one H100, xLSTM 7B generates about 50% faster than Mamba, has the lowest
  time to first token of the compared 7B models and about 70% higher prefill throughput than
  Codestral Mamba.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| xLSTM[1:0] | 2024 | mLSTM blocks of the first paper only; 125M to 2.7B | — |
| xLSTM[0:1] | 2024 | sLSTM blocks only; solves tasks that need to track a state, such as parity | — |
| xLSTM[7:1] | 2024 | Six sLSTM blocks among 48 (3, 5, 7, 40, 42 and 44), at 125M two among 24 (3 and 20) | — |
| xLSTM 7B | 2025 | mLSTM in the width of the model with dense projections and SwiGLU, without convolutions (second architecture of the block) | — |
| xLSTM 7B LCTX | 2025 | Last part of the training with 32K tokens and long texts; 20% on RULER at 131K tokens | — |
| Vision-LSTM | 2024 | mLSTM blocks for images | — |

## Lineage

- **Predecessors:** [Long short-term memory](lstm.md) (scalar cell, gates and cell state),
  [Linear Transformer](linear-transformer.md) (a matrix as memory of a recurrence) and, for the
  training algorithm of xLSTM 7B, [Gated Linear Attention](gated-linear-attention.md).
- **Successors:** xLSTM 7B; no other family in the knowledge base builds on it.
  [Minimal RNN](min-rnn.md) also revives the LSTM in a form that trains in parallel.

## Strengths and weaknesses

### Strengths

- At about 410M parameters and 15B tokens xLSTM[1:0] and xLSTM[7:1] beat Llama, Mamba, RWKV-4/5/6,
  GLA, HGRN2 and RetNet in perplexity, and at 1.3B and 300B tokens xLSTM[1:0] has the best
  perplexity and average accuracy of the compared models.
- Long-context extrapolation and retrieval: trained on 2K tokens, xLSTM stays at 9.01/8.92
  perplexity at 16K against Mamba 14.00 and Llama 337.83, and has the best Long Range Arena average
  rank, including 0.919 on Pathfinder and 0.906 on Retrieval.
- sLSTM's exponential gates with memory mixing solve state-tracking formal languages such as parity
  that mLSTM and Mamba cannot; both exponential gating and matrix memory contribute much to the gain
  over the LSTM (Table 2).
- xLSTM 7B has a constant state, generates about 50% faster than Mamba and reads prompts about 70%
  faster than Codestral Mamba.

### Weaknesses

- xLSTM 7B is mid-range on Open LLM Leaderboard v2 (average 0.260): behind Qwen2.5-7B 0.379,
  Gemma-2-9B 0.346, Llama-3.1-8B 0.275 and DCLM-7B 0.282, with MATH 0.036 and Leaderboard v1 average
  0.613; the authors attribute this to the training data, which has little mathematics and code.
- The first architecture is slow to train and unstable at 7B parameters; the second needs limited
  gates and a special initialization.
- The memory has a fixed capacity: on RULER with 131K tokens the long-context variant reaches only
  20%.
- sLSTM cannot be trained in parallel over the tokens; the 7B model does without it and so loses its
  ability to track a state.
- The speed depends on special GPU kernels, and the released weights have a license with conditions
  for commercial use.

## SiNND

```sinnd
import std.nn

layer MatrixMemory(q: [N, T, H, K], k: [N, T, H, K], v: [N, T, H, V], input: [N, T, H],
                   forget: [N, T, H], C: [N, H, K, V], n: [N, H, K], m: [N, H];
                   eps: float = 1e-6)
    -> (y: [N, T, H, V], next_C: [N, H, K, V], next_n: [N, H, K], next_m: [N, H]) {
    """
    Memory of the mLSTM (paper Eq. 21 to 27). Every token writes `k v'` into the matrix `C` with
    the weight `exp(input)`, after `C` faded by `sigmoid(forget)`; the normalizer `n` collects the
    keys with the same weights. The output is `q' C / max(|q' n|, 1)`. To keep the exponentials
    small, `C` and `n` are stored divided by `exp(m)`, the largest weight so far.
    """
    log_forget = -Softplus(-forget)
    y = scan (q_t, k_t, v_t, input_t, log_forget_t) in (q, k, v, input, log_forget), axis=1 {
        faded = log_forget_t + m
        m = max(faded, input_t)
        keep = Unsqueeze(exp(faded - m), axis=-1)
        write = Unsqueeze(exp(input_t - m), axis=-1) .* k_t
        C = Unsqueeze(keep, axis=-1) .* C + Unsqueeze(write, axis=-1) .* Unsqueeze(v_t, axis=-2)
        n = keep .* n + write
        read = Sum(C .* Unsqueeze(q_t, axis=-1), axes=-2)
        weight = max(abs(Sum(n .* q_t, axes=-1)), exp(-m)) + eps
        yield read ./ Unsqueeze(weight, axis=-1)
    }
    next_C = C
    next_n = n
    next_m = m
}

layer HeadNorm(x: [N, T, H, V]; eps: float) -> (y: [N, T, H * V]) {
    """Layer norm of every head on its own, with one learned factor per channel."""
    param scale: [H * V]
    y = Rearrange(LayerNorm(x; eps, affine=false), [N, T, H, V], [N, T, (H, V)]) .* scale
}

layer MLSTM(x: [N, T, D], C: [N, H, K, V], n: [N, H, K], m: [N, H]; cap: float, eps: float)
    -> (y: [N, T, D], next_C: [N, H, K, V], next_n: [N, H, K], next_m: [N, H]) {
    """
    The mLSTM layer of xLSTM 7B: dense projections of the input to queries, keys, values and an
    output gate, and one input and one forget gate per head, which stay between `-cap` and `cap`.
    """
    q = Rearrange(Linear(x, out=H * K, use_bias=false), [N, T, (H, K)], [N, T, H, K]) * K^-0.5
    k = Rearrange(Linear(x, out=H * K, use_bias=false), [N, T, (H, K)], [N, T, H, K])
    v = Rearrange(Linear(x, out=H * V, use_bias=false), [N, T, (H, V)], [N, T, H, V])
    input = cap * tanh(Linear(x, out=H) / cap)
    forget = cap * tanh(Linear(x, out=H) / cap)
    (h, next_C, next_n, next_m) = MatrixMemory(q, k, v, input, forget, C, n, m)
    gate = Sigmoid(Linear(x, out=H * V, use_bias=false))
    y = Linear(gate .* HeadNorm(h; eps), out=D, use_bias=false)
}

layer Decoder(x: [N, T, D], C: [layers, N, H, K, V], n: [layers, N, H, K], m: [layers, N, H];
              layers: int, hidden: int, cap: float, eps: float)
    -> (y: [N, T, D], next_C: [layers, N, H, K, V], next_n: [layers, N, H, K],
        next_m: [layers, N, H]) {
    """
    `layers` blocks of an mLSTM layer and SwiGLU, each after a normalization, and the final norm.
    """
    (Cs, ns, ms) = for i in 0:layers {
        (a, C_i, n_i, m_i) = MLSTM(RMSNorm(x; eps), C[i], n[i], m[i]; cap, eps)
        x = x + a
        x = x + GatedMLP(RMSNorm(x; eps); hidden)
        yield (C_i, n_i, m_i)
    }
    y = RMSNorm(x; eps)
    next_C = Stack(Cs..., axis=0)
    next_n = Stack(ns..., axis=0)
    next_m = Stack(ms..., axis=0)
}

model XLSTM7B(@dtype(:int64) ids: [N, T]; vocab: int = 50304, dim: int = 4096, layers: int = 32,
              heads: int = 8, keys: int = 256, hidden: int = 10944, cap: float = 15.0,
              score_cap: float = 30.0, eps: float = 1e-6) -> (logits: [N, T, vocab]) {
    """
    xLSTM 7B. `logits[:, t]` scores the token after `ids[:, t]`; a text starts with <|endoftext|>.

    Args:
        keys: width of a query and of a key per head.
        cap: largest size of the input and forget gates before the exponential function.
        score_cap: largest size of a score.
    """
    param words: [vocab, dim]
    C = zeros([layers, N, heads, keys, dim ÷ heads])
    n = zeros([layers, N, heads, keys])
    m = zeros([layers, N, heads])
    (y, _, _, _) = Decoder(Gather(words, ids), C, n, m; layers, hidden, cap, eps)
    logits = score_cap * tanh(Linear(y, out=vocab, use_bias=false) / score_cap)
}

model XLSTM7BGenerate(@dtype(:int64) prompt: [N, P]; vocab: int = 50304, dim: int = 4096,
                      layers: int = 32, heads: int = 8, keys: int = 256, hidden: int = 10944,
                      cap: float = 15.0, eps: float = 1e-6, max_new: int = 128, eos: int = 0)
    -> (output: [N, P + max_new]) {
    """
    Continues every prompt with the most probable tokens until <|endoftext|> or by `max_new`
    tokens. After the prompt every step reads only the last token: the memories are all that is
    kept. The prompts of a batch have the same length.
    """
    param words: [vocab, dim]
    let decoder = Decoder(; layers, hidden, cap, eps)
    let head = Linear(; out=vocab, use_bias=false)
    C = zeros([layers, N, heads, keys, dim ÷ heads])
    n = zeros([layers, N, heads, keys])
    m = zeros([layers, N, heads])
    (y, C, n, m) = decoder(Gather(words, prompt), C, n, m)
    token = ArgMax(head(y[:, P - 1]), axis=-1)
    tokens = Concat(prompt, Expand(arange(eos + 1, start=eos), [N, max_new]), axis=1)
    tokens = Where(arange(P + max_new) .== P, Unsqueeze(token, axis=1), tokens)
    ended = token .== eos
    step = arange(P + 2, start=P + 1)
    while !All(ended), max=max_new - 1 {
        (y, C, n, m) = decoder(Gather(words, Unsqueeze(token, axis=1)), C, n, m)
        token = Where(ended, eos, ArgMax(head(y[:, 0]), axis=-1))
        tokens = Where(arange(P + max_new) .== step, Unsqueeze(token, axis=1), tokens)
        ended = ended .| (token .== eos)
        step = step + 1
    }
    output = tokens
}

layer BlockLinear(x: [N, T, D]; blocks: int) -> (y: [N, T, D]) {
    """Linear map with a block-diagonal matrix: every block of channels has its own weights."""
    param weight: [blocks, D ÷ blocks, D ÷ blocks]
    x = Rearrange(x, [N, T, (blocks, K)], [N, blocks, T, K])
    y = Rearrange(x * weight, [N, blocks, T, K], [N, T, (blocks, K)])
}

layer CausalConv(x: [N, T, D]; kernel: int) -> (y: [N, T, D]) {
    """Depthwise convolution over the current and the `kernel - 1` previous steps, then SiLU."""
    y = SiLU(Conv(x'; out=D, kernel, pad=(kernel - 1, 0), groups=D)')
}

layer MLSTMBlock(x: [N, T, D]; heads: int, inner: int, kernel: int, block: int) -> (y: [N, T, D]) {
    """
    mLSTM layer of the first paper (Figure 11), wider than the model: the input is projected to
    `inner` channels twice, for the memory and for the output gate. Queries and keys see a short
    convolution, values do not. The input and forget gates depend on all three.
    """
    (u, gate) = Split(Linear(x, out=2 * inner, use_bias=false), (inner, inner), axis=-1)
    c = CausalConv(u; kernel)
    q = BlockLinear(c; blocks=inner ÷ block)
    k = BlockLinear(c; blocks=inner ÷ block)
    v = BlockLinear(u; blocks=inner ÷ block)
    qkv = Concat(q, k, v, axis=-1)
    input = Linear(qkv, out=heads)
    forget = Linear(qkv, out=heads)
    q = Rearrange(q, [N, T, (heads, K)], [N, T, heads, K]) * K^-0.5
    k = Rearrange(k, [N, T, (heads, K)], [N, T, heads, K])
    v = Rearrange(v, [N, T, (heads, K)], [N, T, heads, K])
    C = zeros([N, heads, K, K])
    (h, _, _, _) = MatrixMemory(q, k, v, input, forget, C, zeros([N, heads, K]), zeros([N, heads]))
    param skip: [inner]
    h = HeadNorm(h; eps=1e-5) .+ skip .* c
    y = Linear(h .* SiLU(gate), out=D, use_bias=false)
}

layer SLSTMBlock(x: [N, T, D]; heads: int, kernel: int) -> (y: [N, T, D]) {
    """
    sLSTM layer (paper Eq. 8 to 17, Figure 10): an LSTM whose input gate is an exponential
    function, with a normalizer `n` that collects the input gates. The output `h` of the last step
    enters all gates, but only within a head, which is why the steps cannot run in parallel. `c`
    and `n` are stored divided by `exp(m)`.
    """
    let K = D ÷ heads
    param recurrent: [heads, K, 4K]
    param bias: [heads, 4K]
    u = CausalConv(x; kernel)
    input = Rearrange(BlockLinear(u; blocks=heads), [N, T, (heads, K)], [N, T, heads, K])
    forget = Rearrange(BlockLinear(u; blocks=heads), [N, T, (heads, K)], [N, T, heads, K])
    cell = Rearrange(BlockLinear(x; blocks=heads), [N, T, (heads, K)], [N, T, heads, K])
    output = Rearrange(BlockLinear(x; blocks=heads), [N, T, (heads, K)], [N, T, heads, K])
    gates = Concat(input, forget, cell, output, axis=-1) .+ bias
    c = zeros([N, heads, K])
    n = zeros([N, heads, K])
    h = zeros([N, heads, K])
    m = full([N, heads, K], -inf)
    hs = scan g in gates, axis=1 {
        g = g + Squeeze(Unsqueeze(h, axis=2) * recurrent, axis=2)
        (input_t, forget_t, cell_t, output_t) = Split(g, (K, K, K, K), axis=-1)
        faded = m - Softplus(-forget_t)
        m = max(faded, input_t)
        keep = exp(faded - m)
        write = exp(input_t - m)
        c = keep .* c + write .* tanh(cell_t)
        n = keep .* n + write
        h = Sigmoid(output_t) .* c ./ n
        yield h
    }
    y = HeadNorm(hs; eps=1e-5)
}

model XLSTM(@dtype(:int64) ids: [N, T]; vocab: int = 50304, dim: int = 768, layers: int = 24,
            scalar: (int...) = (3, 20), heads: int = 4, inner: int = 1536, hidden: int = 1024,
            kernel: int = 4, block: int = 4) -> (logits: [N, T, vocab]) {
    """
    xLSTM[7:1] of the smallest size (125M) of the first paper, a language model.
    `logits[:, t]` scores the token after `ids[:, t]`.

    Args:
        scalar: the blocks with sLSTM, which also have a feed-forward network; `()` is xLSTM[1:0].
        inner: width inside the mLSTM layers.
        hidden: width of the feed-forward networks.
        block: size of the blocks in the projections to queries, keys and values.
    """
    param words: [vocab, dim]
    x = Gather(words, ids)
    for i in 0:layers {
        let hits = for a in scalar {
            yield ifelse(a == i, 1, 0)
        }
        h = LayerNorm(x; use_bias=false)
        if sum(hits) > 0 {
            x = x + SLSTMBlock(h; heads, kernel)
            x = x + GatedMLP(LayerNorm(x; use_bias=false); hidden, act=GELU)
        } else {
            x = x + MLSTMBlock(h; heads, inner, kernel, block)
        }
    }
    logits = Linear(LayerNorm(x; use_bias=false), out=vocab, use_bias=false)
}
```

- **Fidelity:** faithful to the released xLSTM 7B (`XLSTM7B`) and to the language models of the
  first paper (`XLSTM`), of which no weights exist. The official function for generation always
  writes a given number of tokens; `XLSTM7BGenerate` can also stop at `<|endoftext|>`. Left out: the
  chunkwise form, which computes the same function, the reset of the memory between texts that share
  a training sequence, and dropout. The feed-forward networks of the first paper have the factor 1.3
  of the official code, which gives the parameter counts of the paper; its text says 4/3.
- **Checked:** with the released weights the scores of xLSTM 7B differ by at most 7.9e-4 (range -28
  to 29) from Hugging Face `transformers`, for texts of 1 to 100 tokens, with the same most probable
  token everywhere, and `XLSTM7BGenerate` gives the same tokens as `transformers` run on the whole
  text again for every token. The blocks of the first paper agree with the parallel mLSTM and the
  step-by-step sLSTM of the official code to 2.8e-5 (range -4 to 4) at a small size with random
  weights.
- **Parameters:** 6,865,424,896 for xLSTM 7B, as in the released file: token table and output matrix
  206,045,184 each, 32 blocks of 201,666,576 and the last norm. For the first paper the block gives
  163,690,928 (125M, `[7:1]`), 163,806,144 (`[1:0]`), 409,290,112 (350M), 840,427,392 (760M),
  1,422,559,616 (1.3B) and 2,788,396,032 (2.7B), the numbers of its Tables 3 and 7.
- **Std ops:** `Softplus`, `max`, `Unsqueeze`, `exp`, `Sum`, `abs`, `Rearrange`, `LayerNorm`,
  `Linear`, `tanh`, `Sigmoid`, `RMSNorm`, `GatedMLP`, `Stack`, `zeros`, `Gather`, `ArgMax`,
  `Concat`, `Expand`, `arange`, `Where`, `All`, `SiLU`, `Conv`, `Split`, `full`, `Squeeze`, `GELU`.
- **Local layers:** `MatrixMemory`, `HeadNorm` (std `GroupNorm` has one group axis and biases),
  `MLSTM`, `Decoder`, `BlockLinear`, `CausalConv`, `MLSTMBlock` and `SLSTMBlock`.
- **ONNX:** all three models export with `sinnd-onnx`: `XLSTM7B` has 1,759 nodes and 32 `Scan` loops
  (2,721 nodes with the loop bodies), `XLSTM7BGenerate` 1,785 (5,436) and `XLSTM` 1,346 with 24
  loops (2,079). The weights of the 7B model exceed the 2 GiB of a protobuf file and need
  `--external-data`.

## References

- **Paper:** Maximilian Beck, Korbinian Pöppel, Markus Spanring, Andreas Auer, Oleksandra
  Prudnikova, Michael Kopp, Günter Klambauer, Johannes Brandstetter, Sepp Hochreiter, "xLSTM:
  Extended Long Short-Term Memory", NeurIPS 2024. <https://arxiv.org/abs/2405.04517>
- **Report (7B):** Maximilian Beck, Korbinian Pöppel, Phillip Lippe, Richard Kurle, Patrick M.
  Blies, Günter Klambauer, Sebastian Böck, Sepp Hochreiter, "xLSTM 7B: A Recurrent LLM for Fast and
  Efficient Inference", 2025. <https://arxiv.org/abs/2503.13427>
- **Code:** <https://github.com/NX-AI/xlstm> and <https://github.com/NX-AI/xlstm-jax> (Apache-2.0),
  kernels <https://github.com/NX-AI/mlstm_kernels>
- **Reference implementation:** Hugging Face `transformers` (`xLSTMForCausalLM`), released model
  <https://huggingface.co/NX-AI/xLSTM-7b>
- **Further reading:** Benedikt Alkin et al., "Vision-LSTM: xLSTM as Generic Vision Backbone", 2024.
  <https://arxiv.org/abs/2406.04303>
