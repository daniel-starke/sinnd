---
name: Mamba
aliases: [Mamba-1, S6, selective state space model, Mamba-2, SSD]
authors: [Albert Gu, Tri Dao]
organization: [Carnegie Mellon University, Princeton University]
published: 2023-12-01
field: sequence
fields: [language, audio, time-series, vision/classification, science]
tags: [ssm, state-space-model, selective-scan, s6, parallel-scan, recurrence, linear-time, language-model, long-context, mamba]
parameters:
  Mamba-130M: 129.1M
  Mamba-370M: 372M
  Mamba-790M: 793M
  Mamba-1.4B: 1.4B
  Mamba-2.8B: 2.8B
  Mamba-2-130M: 129.0M
license: Apache-2.0
sinnd: faithful
---

# Mamba

Mamba is a sequence model built on selective state space models: unlike earlier linear state space
models, its step size and input/output matrices depend on the current token, so it can decide what
to keep in or drop from a fixed-size state as it reads the sequence. One homogeneous block without
attention or a separate feed-forward network gives linear-time training, constant-memory decoding
and language models of up to 2.8B parameters that match or beat Transformers of their size.

## Purpose and applications

Transformers keep the whole context in a key-value cache and compare every token with all earlier
ones, which costs quadratic time in the sequence length, while recurrent and state space models
compress the past into a small state and run in linear time. Structured state space models such as
[S4](s4.md) are efficient, but their transition parameters are fixed across time (linear
time-invariant), so they cannot choose, based on content, which tokens to remember. On selective
copying and induction heads this shows as failure: a global convolution can follow a fixed delay,
not the varying gaps of a copied token or the matching key of an induction head.

Mamba makes the parameters of the state space model input-dependent. The continuous step size
`Delta`, the input matrix `B` and the output matrix `C` are projections of the current input, while
the diagonal state matrix `A` stays fixed, and the resulting time-varying recurrence is evaluated by
a hardware-aware parallel scan. The block folds the sequence mixer and the feed-forward gate into
one unit, so a decoder for language modeling is a stack of identical Mamba blocks. This made
selective SSMs a practical backbone: the released language models with 130M to 2.8B parameters beat
Pythia models of the same size on the Pile and on the average of the zero-shot tasks, at linear cost
in sequence length and constant state per layer at inference. Today Mamba blocks are used as general
sequence backbones for language, audio, DNA and time series, and as the linear layers of hybrid
decoders ([Jamba](jamba.md), [Nemotron-H](nemotron-h.md)), vision encoders
([Vision Mamba](vision-mamba.md)) and the later Mamba-2/3 line.

## Key innovations

- **Selection mechanism** (§3.2, Algorithm 2): the SSM parameters `Delta`, `B` and `C` become
  functions of the input: `B = s_B(x)`, `C = s_C(x)` and `Delta = softplus(Parameter + s_Delta(x))`,
  discretized as `A_bar = exp(Delta A)` and `B_bar = Delta B`. `A` is a fixed diagonal matrix
  (S4D-Real initialization `-(n + 1)`), and `Delta` comes from a projection of rank `D / 16`. A
  large `Delta` resets the state and reads the current token, a small one ignores it, and with
  `N = 1` the recurrence is a gated RNN (Theorem 1). This content-aware filtering solves selective
  copying (99.8% against 18.3% for S4) and induction heads, generalizing from sequences of 256
  tokens to a million.
- **Hardware-aware parallel scan** (§3.3): because the selective recurrence is time-varying, it
  cannot be expanded into a convolution. The scan kernel loads `Delta, A, B, C` into SRAM, performs
  discretization and the associative scan without writing the intermediate `(B, L, D, N)` states to
  high-bandwidth memory, and recomputes them in the backward pass. It is 20 to 40 times faster than
  a standard scan in PyTorch, and training needs about the memory of a Transformer with
  FlashAttention-2.
- **The Mamba block** (§3.4, Figure 3): instead of interleaving a sequence mixer with an MLP as H3
  does, Mamba combines both into one homogeneous block. It expands the model width `D` by `E = 2`,
  projects the input to an inner path `x` and a gate `z`, applies a depthwise causal convolution of
  width 4 and SiLU, runs the selective SSM on `x`, multiplies by `SiLU(z)` and projects back. Two
  Mamba blocks have about the `12 D^2` parameters of one Transformer layer with attention and MLP.

## Architecture

Reference variant: Mamba-130M, the smallest released language model: 24 blocks of width 768 with
inner width 1,536 and 16 state values per inner channel. The GPT-NeoX vocabulary of 50,277 tokens is
padded to 50,280 and shared with the output head. There are no positional embeddings.

| Stage | Operation | Output shape |
|---|---|---|
| Input | token ids of the GPT-NeoX tokenizer | `[N, T]` |
| Embedding | learned 50,280 x 768 table, tied with the output head | `[N, T, 768]` |
| 24 blocks | RMS norm; linear 768 → 3,072, split into the input `u` and the gate | `[N, T, 1536]` each |
| | causal depthwise convolution with kernel 4, SiLU | `[N, T, 1536]` |
| | linear 1,536 → 80: 48 values for `Δ`, 16 for `B`, 16 for `C`; linear 48 → 1,536 and softplus give `Δ` | `[N, T, 1536]`, `[N, T, 16]` twice |
| | selective scan `h_t = exp(Δ_t A) h_{t-1} + Δ_t B_t u_t`, `y_t = C_t h_t` | state `[N, 1536, 16]` |
| | add `D u`, multiply by `SiLU(gate)`, linear 1,536 → 768, residual | `[N, T, 768]` |
| Output | RMS norm, product with the transposed token table | `[N, T, 50280]` |

`A = -exp(A_log)` is a learned diagonal matrix with 16 values per channel, set to `-1, ..., -16` at
the start. Only the convolution and the projection to `Δ` have biases. The paper discretizes `A`
exactly (zero-order hold) and `B` with the simpler Euler rule, as in the formula above. For
generation a layer keeps the state and the last three inputs of the convolution.

**Mamba-2** (2024) refines the layer through state space duality (SSD). `A` and `Δ` are one number
per head of 64 channels instead of a matrix, so that the map from input to output is a form of
linear attention with a decay, and it can be computed in chunks by matrix products. This is 2 to 8
times faster than the scan of Mamba and allows larger states: 128 values per channel in the released
models. One projection gives the gate, the input, `B`, `C` and `Δ`; the convolution and SiLU run
over the input, `B` and `C` together; an RMS norm follows the gate. The recurrence itself is that of
Mamba. Mamba-2-130M has 24 blocks of width 768 with 24 heads and a vocabulary padded to 50,288.

## Features

- **Constant cost per token:** a layer keeps a state of fixed size, with no key-value cache; the
  paper measures 4 to 5 times the generation throughput of a Transformer of similar size.
- **State that depends on the content:** `Δ`, `B` and `C` come from the token, so the model can
  keep, ignore or forget by content.
- **Modalities:** the paper evaluates language, DNA and audio; the block is used for images
  ([Vision Mamba](vision-mamba.md)) as well.
- **Checkpoints:** Mamba with 130M, 370M, 790M, 1.4B and 2.8B parameters, Mamba-2 with 130M, 370M,
  780M, 1.3B and 2.7B, and a Mamba-2 with six attention layers (2.7B); base models without
  instruction tuning, Apache-2.0.
- **Implementation:** the official code has fused CUDA and Triton kernels and works on GPUs only;
  Hugging Face `transformers` has a slower version in plain PyTorch.

## Compute and data

- **Training data:** 300B tokens of the Pile for the released models, with the GPT-NeoX tokenizer.
  `mamba-2.8b-slimpj` is trained on 600B tokens of SlimPajama.
- **Training cost:** not reported.
- **Results, language:** perplexity on the Pile (Table 3) of Mamba-130M 10.56 (Pythia-160M 29.64),
  370M 8.28 (Pythia-410M 9.95), 790M 7.33 (Pythia-1B 7.82), 1.4B 6.80 (Pythia-1.4B 7.51) and 2.8B
  6.22 (Pythia-2.8B 6.73). The zero-shot average of Mamba-2.8B is 63.3 against 59.1 for Pythia-2.8B,
  its accuracy on LAMBADA 69.2 against 64.7. Mamba-2-2.7B reaches 6.09, and 5.95 with 6 of 64 layers
  replaced by attention; on the task set of its paper these two average 60.2 and 61.0, Mamba-2.8B
  59.9.
- **Results, synthetic:** selective copying 99.8% (S4 18.3%, H3 57.0%); induction heads trained on
  sequences of 256 tokens still work at 1,048,576 tokens.
- **Results, audio:** SC09 speech generation with 6.1M parameters: negative log-likelihood 1.852 and
  FID 0.94, against 1.925 and 5.08 for WaveNet; the diffusion model DiffWave has an FID of 1.92.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Mamba-370M, 790M, 1.4B, 2.8B | 2023 | Same block with 48 layers of width 1,024, 1,536 and 2,048, and 64 layers of width 2,560 | — |
| Mamba-2 | 2024 | One decay and step size per head, larger state, one projection for all parameters, RMS norm after the gate; 2 to 8 times faster than the scan of Mamba (second model of the block) | — |
| Mamba-2-Attention | 2024 | Mamba-2 with 6 attention layers among 64 at 2.7B; 5.95 perplexity on the Pile | — |
| Vision Mamba | 2024 | Image encoder with scans in both directions and position embeddings | [Vision Mamba](vision-mamba.md) |
| Jamba | 2024 | Seven Mamba layers per attention layer and mixture-of-experts networks | [Jamba](jamba.md) |
| Nemotron-H | 2025 | Hybrid of Mamba-2, grouped-query attention and feed-forward layers | [Nemotron-H](nemotron-h.md) |
| Mamba-3 | 2026 | More accurate discretization, complex state as a rotation of `B` and `C`, several inputs and outputs per state | [Mamba-3](mamba-3.md) |

## Lineage

- **Predecessors:** [S4](s4.md) and S4D (state space layers, initialization of the diagonal matrix),
  [H3](h3.md) (language model of state space layers and gates), and gated recurrent networks such as
  [LSTM](lstm.md) and [GRU](gru.md), whose gates correspond to `Delta`.
- **Successors:** Mamba-2 (state space duality, scalar decay, larger states), [Mamba-3](mamba-3.md)
  (trapezoidal complex state and MIMO), [Vision Mamba](vision-mamba.md) (bidirectional vision
  encoder), hybrid decoders [Jamba](jamba.md), [Hymba](hymba.md) and [Nemotron-H](nemotron-h.md),
  and hybrids with other gated recurrences such as [Kimi Linear](kimi-linear.md) and
  [Qwen3-Next](qwen3-next.md).

## Strengths and weaknesses

### Strengths

- Better perplexity than Pythia on the Pile from 130M to 2.8B parameters, with linear cost in the
  length and a constant cost per generated token.
- Solves selective copying and induction heads, where state space models with fixed parameters fail,
  and extrapolates to sequences 4,000 times longer than in training.
- One kind of block replaces attention and MLP.
- The layer can replace attention layers one by one, which made it the base of many hybrids.

### Weaknesses

- A fixed-size state compresses the past; looking up details in a long context is weaker than with
  attention, which is why hybrids add a few attention layers.
- The recurrence is no convolution, so fast training needs custom kernels.
- The scan of the first version cannot use the matrix units of GPUs, which limits its state to 16
  values per channel in practice; Mamba-2 removes this limit.

## SiNND

```sinnd
import std.nn

layer SelectiveSSM(u: [N, L, D], delta: [N, L, D], A: [D, S], B: [N, L, S], C: [N, L, S],
                   h: [N, D, S]) -> (y: [N, L, D], last: [N, D, S]) {
    """
    Selective state space model (paper Algorithm 2): `h_t = exp(Δ_t A) h_t-1 + Δ_t B_t u_t` and
    `y_t = C_t h_t` with `S` state values per channel. The step size `Δ` and the matrices `B` and
    `C` depend on the input. The recurrence starts from `h`, and `last` is its final state.
    """
    y = scan (u_t, delta_t, B_t, C_t) in (u, delta, B, C), axis=1 {
        step = Unsqueeze(delta_t, axis=-1)
        h = exp(step .* A) .* h .+ step .* Unsqueeze(u_t, axis=-1) .* Unsqueeze(B_t, axis=1)
        yield Sum(h .* Unsqueeze(C_t, axis=1), axes=-1)
    }
    last = h
}

layer CausalConv(x: [N, L, W], window: [N, K, W]) -> (y: [N, L, W], next_window: [N, K, W]) {
    """
    Depthwise convolution over the current and the `K` previous steps, then SiLU; `window` holds
    the inputs before `x`.
    """
    text = Concat(window, x, axis=1)
    y = SiLU(Conv(text', out=W, kernel=K + 1, groups=W)')
    next_window = text[:, L:end]
}

layer MambaMixer(x: [N, L, D], window: [N, K, W], h: [N, W, S])
    -> (y: [N, L, D], next_window: [N, K, W], last: [N, W, S]) {
    """
    Mamba block (paper §3.4) of inner width `W`: a short convolution and the selective model,
    multiplied by a gate. The state matrix is diagonal with `S` values per channel, and `Δ` comes
    from a projection of rank `D / 16`.
    """
    let rank = cdiv(D, 16)
    param A_log: [W, S]
    param skip: [W]
    (u, gate) = Split(Linear(x, out=2W, use_bias=false), (W, W), axis=-1)
    (u, next_window) = CausalConv(u, window)
    (rate, B, C) = Split(Linear(u, out=rank + 2S, use_bias=false), (rank, S, S), axis=-1)
    delta = Softplus(Linear(rate, out=W))
    (y, last) = SelectiveSSM(u, delta, -exp(A_log), B, C, h)
    y = Linear((y + skip .* u) .* SiLU(gate), out=D, use_bias=false)
}

layer Mamba2Mixer(x: [N, L, D], window: [N, K, V], h: [N, W, S]; heads: int)
    -> (y: [N, L, D], next_window: [N, K, V], last: [N, W, S]) {
    """
    Mamba-2 block (state space duality): the channels are split into `heads`, and `Δ`, the decay
    `A` and the skip weight are one number per head, so that the map from input to output is a
    linear attention with a decay. One projection gives the gate, the input, `B`, `C` and `Δ`.
    """
    let width = W ÷ heads
    param A_log: [heads]
    param skip: [heads]
    param dt_bias: [heads]
    (gate, u, rate) = Split(Linear(x, out=W + V + heads, use_bias=false), (W, V, heads), axis=-1)
    (u, next_window) = CausalConv(u, window)
    (u, B, C) = Split(u, (W, S, S), axis=-1)
    # one value per head, repeated for its channels
    channel = FloorDiv(arange(W), width)
    delta = Gather(Softplus(rate .+ dt_bias), channel, axis=2)
    A = Expand(Unsqueeze(Gather(-exp(A_log), channel), axis=1), [W, S])
    (y, last) = SelectiveSSM(u, delta, A, B, C, h)
    y = y + Gather(skip, channel) .* u
    y = Linear(RMSNorm(y .* SiLU(gate)), out=D, use_bias=false)
}

layer Decoder(x: [N, L, D], windows: [layers, N, K, W], states: [layers, N, H, S]; layers: int,
              mixer: layer)
    -> (y: [N, L, D], next_windows: [layers, N, K, W], next_states: [layers, N, H, S]) {
    """`layers` residual blocks with a mixer after an RMS norm, and the final norm."""
    (ws, hs) = for i in 0:layers {
        (a, w, h) = mixer(RMSNorm(x), windows[i], states[i])
        x = x + a
        yield (w, h)
    }
    y = RMSNorm(x)
    next_windows = Stack(ws..., axis=0)
    next_states = Stack(hs..., axis=0)
}

model Mamba(@dtype(:int64) ids: [N, T]; vocab: int = 50280, dim: int = 768, layers: int = 24,
            states: int = 16, kernel: int = 4, expand: int = 2) -> (logits: [N, T, vocab]) {
    """Mamba-130M. `logits[:, t]` scores the token after `ids[:, t]`."""
    param words: [vocab, dim]
    let inner = expand * dim
    windows = zeros([layers, N, kernel - 1, inner])
    memory = zeros([layers, N, inner, states])
    (y, _, _) = Decoder(Gather(words, ids), windows, memory; layers, mixer=MambaMixer)
    logits = y * words'
}

model Mamba2(@dtype(:int64) ids: [N, T]; vocab: int = 50288, dim: int = 768, layers: int = 24,
             states: int = 128, kernel: int = 4, expand: int = 2, head_dim: int = 64)
    -> (logits: [N, T, vocab]) {
    """Mamba-2-130M. `logits[:, t]` scores the token after `ids[:, t]`."""
    param words: [vocab, dim]
    let inner = expand * dim
    windows = zeros([layers, N, kernel - 1, inner + 2 * states])
    memory = zeros([layers, N, inner, states])
    (y, _, _) = Decoder(Gather(words, ids), windows, memory; layers,
                        mixer=Mamba2Mixer(; heads=inner ÷ head_dim))
    logits = y * words'
}

model MambaGenerate(@dtype(:int64) prompt: [N, P]; vocab: int = 50280, dim: int = 768,
                    layers: int = 24, states: int = 16, kernel: int = 4, expand: int = 2,
                    max_new: int = 128, eos: int = 0) -> (output: [N, P + max_new]) {
    """
    Continues every prompt with the most probable tokens until <|endoftext|> or by `max_new`
    tokens. After the prompt every step reads only the last token: the state and the inputs of
    the last three steps are all that a layer keeps, however long the text is. The prompts of a
    batch have the same length.
    """
    param words: [vocab, dim]
    let inner = expand * dim
    let decoder = Decoder(; layers, mixer=MambaMixer)
    windows = zeros([layers, N, kernel - 1, inner])
    memory = zeros([layers, N, inner, states])
    (y, windows, memory) = decoder(Gather(words, prompt), windows, memory)
    token = ArgMax(y[:, P - 1] * words', axis=-1)
    tokens = Concat(prompt, Expand(arange(eos + 1, start=eos), [N, max_new]), axis=1)
    tokens = Where(arange(P + max_new) .== P, Unsqueeze(token, axis=1), tokens)
    ended = token .== eos
    step = arange(P + 2, start=P + 1)
    while !All(ended), max=max_new - 1 {
        (y, windows, memory) = decoder(Gather(words, Unsqueeze(token, axis=1)), windows, memory)
        token = Where(ended, eos, ArgMax(y[:, 0] * words', axis=-1))
        tokens = Where(arange(P + max_new) .== step, Unsqueeze(token, axis=1), tokens)
        ended = ended .| (token .== eos)
        step = step + 1
    }
    output = tokens
}
```

- **Fidelity:** faithful to the released Mamba-130M and Mamba-2-130M. `MambaGenerate` generates with
  the recurrence; `Mamba2` works the same way with `mixer=Mamba2Mixer(...)` in the decoder. Left
  out: the fused kernels, which compute the same function, and sampling (the official script draws
  from the most probable tokens only when asked to; its default is the most probable one).
- **Checked:** with the released weights the logits differ by at most 1.2e-3 (Mamba, range -97 to
  94) and 7.7e-4 (Mamba-2, range -172 to 160) from Hugging Face `transformers`, for texts of 1 to
  250 tokens, with the same most probable token everywhere. `MambaGenerate` gives the same tokens as
  `transformers` run on the whole text again for every token.
- **Selective scan:** std has the layer `SelectiveScan` for the same recurrence; the block writes it
  out because generation has to start from a given state and return the last one.
- **Parameters:** 129,135,360 for Mamba-130M: token table 38.6M, 24 blocks of 3,771,648 and the last
  norm. 128,989,632 for Mamba-2-130M: token table 38.6M, 24 blocks of 3,765,320 and the last norm.
- **Std ops:** `Unsqueeze`, `exp`, `Sum`, `Concat`, `SiLU`, `Conv`, `Split`, `Linear`, `Softplus`,
  `FloorDiv`, `arange`, `Gather`, `Expand`, `RMSNorm`, `Stack`, `zeros`, `ArgMax`, `Where`, `All`.
- **Local layers:** `SelectiveSSM`, `CausalConv`, `MambaMixer`, `Mamba2Mixer` and `Decoder`.
- **ONNX:** all three models export with `sinnd-onnx`: `Mamba` has 787 nodes and 24 `Scan` loops
  (1,099 nodes with the loop bodies), `Mamba2` 983 (1,295) and `MambaGenerate` 818 (2,189).

## References

- **Paper:** Albert Gu, Tri Dao, "Mamba: Linear-Time Sequence Modeling with Selective State Spaces",
  2023. <https://arxiv.org/abs/2312.00752>
- **Code:** <https://github.com/state-spaces/mamba> (Apache-2.0)
- **Reference implementation:** Hugging Face `transformers` (`MambaForCausalLM`,
  `Mamba2ForCausalLM`); released weights <https://huggingface.co/state-spaces/mamba-130m-hf> and
  <https://huggingface.co/state-spaces/mamba2-130m>
- **Further reading:** Tri Dao, Albert Gu, "Transformers are SSMs: Generalized Models and Efficient
  Algorithms Through Structured State Space Duality", ICML 2024 (Mamba-2).
  <https://arxiv.org/abs/2405.21060>
