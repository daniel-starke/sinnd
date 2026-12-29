---
name: Mamba-3
aliases: [Mamba3, Mamba-3-SISO, Mamba-3-MIMO]
authors: [Aakash Lahoti, Kevin Y. Li, Berlin Chen, Caitlin Wang, Aviv Bick, et al.]
organization: [Carnegie Mellon University, Princeton University, Together AI, Cartesia AI]
published: 2026-03-16
venue: ICLR 2026
field: sequence
fields: [language]
tags: [ssm, state-space-model, mamba, complex-state, rotary-embedding, trapezoidal, mimo, linear-attention, language-model, open-weights]
parameters:
  Mamba-3-SISO-187M: 186.8M
  Mamba-3-MIMO-187M: 187.3M
  Mamba-3-SISO-1.5B: 1.49B
  Mamba-3-MIMO-1.5B: 1.50B
license: Apache-2.0
sinnd: faithful
---

# Mamba-3

Mamba-3 is the successor of Mamba-2, designed for inference rather than training speed: it makes the
state space recurrence second-order accurate with a data-dependent trapezoid, gives the state a
complex, rotating transition written as a data-dependent RoPE on `B` and `C`, and turns the single
input/output per head into a multi-input, multi-output one. The model gains the state tracking that
Mamba-2 lacks, and the released 1.5B MIMO model beats Transformers and Mamba-2 of the same size on
FineWeb-Edu perplexity.

## Purpose and applications

Sub-quadratic sequence models keep decoding cost linear in the context and their memory constant,
but they compress the past into a fixed state that is often too small in practice: Mamba-2 fails on
simple state-tracking tasks such as parity, and their decode step reads far more state than it
computes, so it is memory-bound on modern accelerators. Mamba-3 addresses all three with one view of
the state space model: a better discretization, a richer (complex) transition, and more parallel
work per byte of state. The result is a drop-in backbone for language models and for hybrids that
interleave it with a few attention layers.

## Key innovations

- **Exponential-trapezoidal discretization**: the state-input integral is approximated by a
  data-dependent convex combination of both interval endpoints,
  `h_t = e^(Δ_t A_t) h_t-1 + (1 - λ_t) Δ_t e^(Δ_t A_t) B_t-1 x_t-1 + λ_t Δ_t B_t x_t` with
  `λ_t = sigmoid(·)`, which is second-order accurate and recovers Mamba-2's Euler rule at `λ_t = 1`.
  The two `B x` terms act as a width-two convolution *inside* the recurrence.
- **Complex-valued state as a rotation**: a complex diagonal `A + iθ` becomes a real state with
  `2x2` rotation blocks; applying the block-diagonal rotations to `B` and `C` instead of the state
  ("RoPE trick") costs no complex arithmetic, and lets the model solve parity and modular
  arithmetic, which Mamba-2 cannot.
- **Multi-input, multi-output (MIMO)**: each head carries `rank` key/value pairs through one state,
  `H_t = a_t H_t-1 + B_t X_t^T` and `Y_t = H_t^T C_t`, so a decoding step computes more per byte of
  state it reads. The inputs and gates of the `rank` channels are one projection times learned
  scales, so the number of parameters grows little.
- **Simpler block**: `B` and `C` get an RMS norm and a learned bias per head, which together with
  the new discretization makes the short convolution of Mamba and Mamba-2 redundant (15.72
  perplexity without and 15.85 with it at 440M); SwiGLU networks alternate with the mixers as in
  LLaMA.

## Architecture

A Mamba-3 decoder is a stack of LLaMA-style pre-norm blocks alternating a Mamba-3 mixer with a
SwiGLU feed-forward. Reference variant: MIMO 1.5B, 24 layers of width 2,048.

| Stage | Operation | Output shape |
|---|---|---|
| Input | token ids | `[N, T]` |
| Embedding | 128,256 x 2,048, tied with the head | `[N, T, 2048]` |
| Block, mixer | RMSNorm, one projection to `z, x, B, C, Δ, A, λ, θ` | `[N, T, 2048]` |
| | RMSNorm on `B` and `C`, rotation, recurrence of rank 4 | 64 heads of 64 channels, state 128 per channel |
| | times `SiLU` of the gate, sum over the rank, output projection, residual | `[N, T, 2048]` |
| Block, feed-forward | RMSNorm, SwiGLU of width 3,840, residual | `[N, T, 2048]` |
| Output | RMSNorm, head tied with the embedding | `[N, T, 128256]` |

One projection gives the gate `z`, the input `x`, `B`, `C`, the step `Δ`, the decay `A`, the weight
`λ` and 32 rotation angles `θ`. `A` is limited to values below zero by `-(1 + a)` for `a ≥ 0` and
`-1 / (1 - a)` otherwise. `B` and `C` are normalized, get their bias and are rotated by the sum of
the angles so far, which grows by `tanh(θ) π Δ` per step. The state of a head has 128 values per
channel; 32 angles turn 64 of them, in the pairs `(i, i + 64)` of the MIMO models or in pairs of
neighbors in the SISO models, and the other 64 are not turned. The rank does not change the size of
the state. For generation a layer keeps the state, the angles and the last `B` and input.

## Features

- Constant cost and memory per generated token; no key-value cache and no position encoding other
  than the rotation that depends on the input.
- Released base models: SISO with 187M, 443M, 893M and 1.5B parameters, MIMO of rank 4 with 187M and
  1.5B, with the Llama 3.1 tokenizer (Apache-2.0).
- Trained on texts of 2,048 tokens. The paper also trains hybrids with one attention layer without
  positions per five Mamba-3 layers; they are not released.
- Custom kernels: Triton and TileLang for reading a text in parallel, CuTe for the decoding step.

## Compute and data

- **Training data:** 100B tokens of FineWeb-Edu, Llama-3.1 tokenizer, 2,048-token context.
- **Training cost:** not reported; the baselines (Transformer, Mamba-2, Gated DeltaNet) are trained
  in the same way.
- **Results:** MIMO 1.5B reaches 10.24 perplexity on FineWeb-Edu against 10.47 for Mamba-2 and 10.51
  for the Transformer baseline, and 57.6 average on nine zero-shot language tasks against 55.7 and
  55.4; SISO 1.5B 10.35 / 56.4.
- **State tracking:** parity 100%, modular arithmetic 98.5% (without brackets) and 87.8% (with
  brackets) for Mamba-3, against 0.9% / 47.8% / 0.9% for Mamba-2.
- **Decode latency:** a single bf16 decode step at state 128 takes 0.156 ms for SISO and 0.179 ms
  for MIMO against 0.203 ms for Mamba-2 and 0.257 ms for GDN (batch 128, one H100).

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Mamba-3 SISO | 2026 | one input and output per head, wider feed-forward network, neighboring state channels rotated in pairs (`rank=1`) | — |
| Mamba-3 MIMO | 2026 | rank 4 with a smaller feed-forward network, so that both have about the same number of parameters | — |
| Mamba-3 hybrid | 2026 | one attention layer without positions per five Mamba-3 layers; an RMS norm per head before the gate improves the retrieval in texts longer than in training | — |
| Mamba-2 | 2024 | real-valued state, simpler discretization, short causal convolution, RMS norm after the gate and no feed-forward network | [Mamba](mamba.md) |
| Gated DeltaNet | 2024 | replaces the value stored for a key instead of adding to it | [Gated DeltaNet](gated-deltanet.md) |

## Lineage

- **Predecessors:** [Mamba](mamba.md) and Mamba-2; [S4](s4.md), whose complex state Mamba had given
  up; rotary position embeddings, whose rotation here depends on the input.
- **Related:** [Gated DeltaNet](gated-deltanet.md), used in [Qwen3-Next](qwen3-next.md), and
  [Kimi Linear](kimi-linear.md) update the state by the delta rule instead.

## Strengths and weaknesses

### Strengths

- Solves state-tracking tasks on which Mamba-2 fails, and reaches the perplexity of Mamba-2 with
  half the state size (MIMO).
- The mixer is simpler: one projection and a recurrence, without a convolution.
- A decoding step of the MIMO model takes 0.179 ms against 0.156 ms for SISO, both less than Mamba-2
  (0.203 ms) with 16-bit numbers and state size 128.

### Weaknesses

- The state has a fixed size: finding facts in semi-structured and unstructured text is weaker than
  with a Transformer (e.g. 36.3 against 48.9 on SWDE).
- The official implementation needs custom GPU kernels; the decoding step is tested on H100 only.

## SiNND

```sinnd
import std.nn

layer Rotate(x: [N, T, H, R, S], cosine: [N, T, H, A], sine: [N, T, H, A]; neighbors: bool)
    -> (y: [N, T, H, R, S]) {
    """
    Rotates the first `A` pairs of the last dim by one angle each. The pairs are the channels
    `(i, i + S / 2)`, or `(2i, 2i + 1)` with `neighbors`.
    """
    if neighbors {
        pairs = Reshape(x, [N, T, H, R, S ÷ 2, 2])
        (a, b) = (pairs[..., 0], pairs[..., 1])
    } else {
        (a, b) = Split(x, (S ÷ 2, S ÷ 2), axis=-1)
    }
    c = Unsqueeze(cosine, axis=3)
    s = Unsqueeze(sine, axis=3)
    (a0, b0) = (a[..., 0:A], b[..., 0:A])
    a = Concat(a0 .* c .- b0 .* s, a[..., A:end], axis=-1)
    b = Concat(a0 .* s .+ b0 .* c, b[..., A:end], axis=-1)
    if neighbors {
        y = Reshape(Stack(a, b, axis=-1), [N, T, H, R, S])
    } else {
        y = Concat(a, b, axis=-1)
    }
}

layer Mamba3Mixer(x: [N, T, D], angle: [N, H, A], h: [N, H, S, W], b: [N, 1, H, R, S],
                  u: [N, 1, H, R, W]; mimo: bool, limit: float = 1e-4)
    -> (y: [N, T, D], last_angle: [N, H, A], last_h: [N, H, S, W], last_b: [N, 1, H, R, S],
        last_u: [N, 1, H, R, W]) {
    """
    Mamba-3 mixer with `H` heads of `W` channels and `S` state values per channel. Every head
    reads and writes its state with `R` vectors `B` and `C` at once (MIMO). The recurrence is

        h_t = α_t h_t-1 + (1 - λ_t) Δ_t α_t B_t-1 u_t-1 + λ_t Δ_t B_t u_t,    α_t = exp(Δ_t A_t)

    and `y_t = C_t h_t`, the exponential-trapezoidal rule. The complex part of the state matrix is a
    rotation of `B` and `C` by the angles summed so far. `angle`, `h`, `b` and `u` are the state
    after the text before `x`.
    """
    let inner = H * W
    param dt_bias: [H]
    param B_bias: [H, R, S]
    param C_bias: [H, R, S]
    param skip: [H]
    (gate, v, B, C, rate, decay, trapezoid, turn) =
        Split(Linear(x, out=2 * inner + 2R * S + 3H + A, use_bias=false),
              (inner, inner, R * S, R * S, H, H, H, A), axis=-1)

    # step size, decay A <= -limit, and the weights of the two ends of every step
    delta = Softplus(rate .+ dt_bias)
    A_t = max(decay, 0.0) .+ 1.0 ./ (1.0 .- min(decay, 0.0))
    alpha = exp(-max(A_t, limit) .* delta)
    lambda = sigmoid(trapezoid)
    before = (1.0 .- lambda) .* delta .* alpha
    now = lambda .* delta

    B = Unsqueeze(RMSNorm(Rearrange(B, [N, T, (R, S)], [N, T, R, S])), axis=2) .+ B_bias
    C = Unsqueeze(RMSNorm(Rearrange(C, [N, T, (R, S)], [N, T, R, S])), axis=2) .+ C_bias
    steps = 3.141592653589793 * Unsqueeze(delta, axis=3) .* Unsqueeze(tanh(turn), axis=2)
    angles = CumSum(steps, axis=1) .+ Unsqueeze(angle, axis=1)
    B = Rotate(B, cos(angles), sin(angles); neighbors=!mimo)
    C = Rotate(C, cos(angles), sin(angles); neighbors=!mimo)

    v = Unsqueeze(Rearrange(v, [N, T, (H, W)], [N, T, H, W]), axis=3)
    gate = Unsqueeze(Rearrange(gate, [N, T, (H, W)], [N, T, H, W]), axis=3)
    if mimo {
        param in_scale: [H, R, W]
        param gate_scale: [H, R, W]
        v = v .* in_scale
        gate = gate .* gate_scale
    }
    old_B = Concat(b, B, axis=1)
    old_v = Concat(u, v, axis=1)
    write = Reshape(before, [N, T, H, 1, 1]) .* (old_B[:, 0:T]' * old_v[:, 0:T])
    write = write .+ Reshape(now, [N, T, H, 1, 1]) .* (B' * v)
    out = scan (w_t, a_t, c_t) in (write, alpha, C), axis=1 {
        h = Reshape(a_t, [N, H, 1, 1]) .* h .+ w_t
        yield c_t * h
    }
    out = (out .+ Reshape(skip, [H, 1, 1]) .* v) .* SiLU(gate)
    if mimo {
        param out_scale: [H, R, W]
        out = out .* out_scale
    }
    y = Linear(Rearrange(Sum(out, axes=3), [N, T, H, W], [N, T, (H, W)]), out=D, use_bias=false)
    last_angle = angles[:, T - 1]
    last_h = h
    last_b = B[:, T - 1:T]
    last_u = v[:, T - 1:T]
}

layer Decoder(x: [N, T, D], angles: [layers, N, H, A], states: [layers, N, H, S, W],
              inputs: [layers, N, 1, H, R, S], values: [layers, N, 1, H, R, W]; layers: int,
              hidden: int, mimo: bool)
    -> (y: [N, T, D], next_angles: [layers, N, H, A], next_states: [layers, N, H, S, W],
        next_inputs: [layers, N, 1, H, R, S], next_values: [layers, N, 1, H, R, W]) {
    """Blocks of a Mamba-3 mixer and a SwiGLU network, each after an RMS norm; the final norm."""
    (a, h, b, u) = for i in 0:layers {
        (m, a, h, b, u) = Mamba3Mixer(RMSNorm(x), angles[i], states[i], inputs[i], values[i]; mimo)
        x = x + m
        x = x + GatedMLP(RMSNorm(x); hidden)
        yield (a, h, b, u)
    }
    y = RMSNorm(x)
    next_angles = Stack(a..., axis=0)
    next_states = Stack(h..., axis=0)
    next_inputs = Stack(b..., axis=0)
    next_values = Stack(u..., axis=0)
}

model Mamba3(@dtype(:int64) ids: [N, T]; vocab: int = 128256, dim: int = 2048, layers: int = 24,
             hidden: int = 3840, states: int = 128, head_dim: int = 64, rank: int = 4,
             expand: int = 2) -> (logits: [N, T, vocab]) {
    """
    Mamba-3 MIMO 1.5B, or a model with one vector per head (SISO) for `rank=1`. `logits[:, t]`
    scores the token after `ids[:, t]`.
    """
    param words: [vocab, dim]
    let heads = expand * dim ÷ head_dim
    angles = zeros([layers, N, heads, states ÷ 4])
    memory = zeros([layers, N, heads, states, head_dim])
    inputs = zeros([layers, N, 1, heads, rank, states])
    values = zeros([layers, N, 1, heads, rank, head_dim])
    (y, _, _, _, _) = Decoder(Gather(words, ids), angles, memory, inputs, values; layers, hidden,
                              mimo=rank > 1)
    logits = y * words'
}

model Mamba3Generate(@dtype(:int64) prompt: [N, P]; vocab: int = 128256, dim: int = 2048,
                     layers: int = 24, hidden: int = 3840, states: int = 128,
                     head_dim: int = 64, rank: int = 4, expand: int = 2, max_new: int = 128,
                     eos: int = 128001) -> (output: [N, P + max_new]) {
    """
    Continues every prompt with the most probable tokens until <|end_of_text|> or by `max_new`
    tokens. After the prompt every step reads only the last token and the state of the layers,
    whose size does not grow. The prompts of a batch have the same length.
    """
    param words: [vocab, dim]
    let heads = expand * dim ÷ head_dim
    let decoder = Decoder(; layers, hidden, mimo=rank > 1)
    angles = zeros([layers, N, heads, states ÷ 4])
    memory = zeros([layers, N, heads, states, head_dim])
    inputs = zeros([layers, N, 1, heads, rank, states])
    values = zeros([layers, N, 1, heads, rank, head_dim])
    (y, angles, memory, inputs, values) =
        decoder(Gather(words, prompt), angles, memory, inputs, values)
    token = ArgMax(y[:, P - 1] * words', axis=-1)
    tokens = Concat(prompt, Expand(arange(eos + 1, start=eos), [N, max_new]), axis=1)
    tokens = Where(arange(P + max_new) .== P, Unsqueeze(token, axis=1), tokens)
    ended = token .== eos
    step = arange(P + 2, start=P + 1)
    while !All(ended), max=max_new - 1 {
        (y, angles, memory, inputs, values) =
            decoder(Gather(words, Unsqueeze(token, axis=1)), angles, memory, inputs, values)
        token = Where(ended, eos, ArgMax(y[:, 0] * words', axis=-1))
        tokens = Where(arange(P + max_new) .== step, Unsqueeze(token, axis=1), tokens)
        ended = ended .| (token .== eos)
        step = step + 1
    }
    output = tokens
}
```

- **Fidelity:** faithful to the released models, by default MIMO 1.5B; `rank=1` with the
  feed-forward width of the SISO models gives those. The 187M models have `dim=768`, `layers=12` and
  `hidden=1280` (MIMO) or `hidden=1536` (SISO). The feed-forward width of the configuration file is
  rounded up to a multiple of 128 (3,824 to 3,840). Left out: the norm on the output of the mixer
  (off in the released models) and the hybrid models with attention.
- **Checked:** with the released weights of both 187M models the logits differ by at most 7.9e-5
  (range -26 to 31) from a transcription of the official modules and their recurrent reference
  functions, for texts of 1 to 150 tokens, with the same most probable token everywhere. The
  generated tokens are equal.
- **Angles:** the block does not reduce the summed angles modulo `2π`, like the reference function
  of the MIMO kernel; the kernels for generation do.
- **Parameters:** 1,497,082,880 for MIMO 1.5B, 187,291,968 for MIMO 187M and 186,849,600 for SISO
  187M; the last two are those of the checkpoints without the second copy of the token table.
- **Std ops:** `Reshape`, `Split`, `Unsqueeze`, `Concat`, `Stack`, `Linear`, `Softplus`, `max`,
  `min`, `exp`, `sigmoid`, `RMSNorm`, `Rearrange`, `tanh`, `CumSum`, `cos`, `sin`, `SiLU`, `Sum`,
  `GatedMLP`, `zeros`, `Gather`, `ArgMax`, `Expand`, `arange`, `Where`, `All`.
- **Local layers:** `Rotate`, `Mamba3Mixer` and `Decoder`.
- **ONNX:** both models export with `sinnd-onnx`; `Mamba3` has 3,089 nodes and 24 `Scan` loops,
  3,209 nodes with the loop bodies. The weights of the 1.5B model take 6 GB as 32-bit numbers and
  need `--external-data` or `--weights inputs`.

## References

- **Paper:** Aakash Lahoti, Kevin Y. Li, Berlin Chen, Caitlin Wang, Aviv Bick, J. Zico Kolter, Tri
  Dao, Albert Gu, "Mamba-3: Improved Sequence Modeling using State Space Principles", ICLR 2026.
  <https://arxiv.org/abs/2603.15569>
- **Code:** <https://github.com/state-spaces/mamba> (Apache-2.0)
- **Reference implementation:** `mamba_ssm/modules/mamba3.py` in the same repository; released
  weights <https://huggingface.co/state-spaces/mamba3-mimo-187m> and five more models
- **Further reading:** Tri Dao, Albert Gu, "Transformers are SSMs: Generalized Models and Efficient
  Algorithms Through Structured State Space Duality", ICML 2024 (Mamba-2).
  <https://arxiv.org/abs/2405.21060>
