---
name: Forgetting Transformer
aliases: [FoX]
authors: [Zhixuan Lin, Evgenii Nikishin, Xu Owen He, Aaron Courville]
organization: [Mila, Université de Montréal, Google DeepMind]
published: 2025-03-03
venue: ICLR 2025
field: language
fields: [sequence]
tags: [transformer, decoder-only, attention, forget-gate, long-context, length-extrapolation, language-model, autoregressive, softmax-attention]
parameters:
  FoX (Pro) 760M: 759M
  FoX (LLaMA) 760M: 757M
  FoX (Pro) 360M: 360M
  FoX (Pro) 125M: 125M
compute:
  FoX (Pro) 760M: 2.72 GFLOPs/token @ 16K context
license: MIT
sinnd: faithful
---

# Forgetting Transformer

The Forgetting Transformer (FoX) puts a forget gate into softmax attention: a data-dependent scalar
per head and timestep down-weights old keys by adding the sum of log gates between query and key to
the attention logits. This gives a learnable, data-dependent ALiBi bias that stays compatible with
FlashAttention, needs no positional embeddings, and improves language modeling on long texts, also
on texts longer than those of the training, and the average of tasks with short texts.

## Purpose and applications

Recurrent sequence models rely on a forget gate to decide how much of the past state to keep, while
standard softmax attention has no explicit way to forget. Forgetting Attention adds a scalar forget
gate `f_t = sigmoid(w_fᵀ x_t + b_f)` per head to the attention score before the softmax, so the
attention weight of key `j` for query `i` is the ordinary dot product multiplied by
`F_ij = prod_{l=j+1..i} f_l`. A large gate near one keeps distant keys; a small gate decays them
geometrically, and the gate can depend on the input at every token.

The intended use is language modeling with long and short texts. The authors train 760M-parameter
models on 48B tokens of LongCrawl64 with 16,384-token inputs and evaluate them on 65,536-token
contexts, needle-in-a-haystack retrieval, LM-eval-harness and LongBench. A follow-up (Adaptive
Computation Pruning for the Forgetting Transformer) uses the cumulative gate values to prune
attention computation.

## Key innovations

- **Forget gate in softmax attention** (§3, Eq. 11-13): each head computes one scalar
  `f_t = sigmoid(w_fᵀ x_t + b_f)` per token. With `c_i = Σ_{l≤i} log f_l`, the causal attention
  score becomes `q_iᵀ k_j + D_ij` with `D_ij = c_i - c_j` for `j ≤ i`, so the output is
  `softmax(Q Kᵀ / √d + D) V`. The idea comes from the parallel form of linear attention with a
  forget gate, and the gate is a data-dependent generalization of ALiBi (a fixed gate
  `f_t = exp(-m_h)` gives ALiBi's slope `m_h`).
- **FlashAttention compatibility** (§3): compute the prefix sums `c_i` once per head in `O(L)`
  memory, then add `c_i - c_j` to each tile of `Q Kᵀ` inside the FlashAttention loop. No `L × L`
  decay matrix is stored in HBM, and the extra parameters are only `d + 1` per head.
- **No positional embeddings required** (§3, §4.5): FoX without rotary positions is better than a
  Transformer with them (`θ = 500000`). Adding them to FoX (Pro) does not help (6.63 against 6.62
  perplexity), while a Transformer without them is very poor (29.30 against 7.49).
- **Pro block design** (Figure 1, Appendix A): output gate `g_t = sigmoid(W_g x_t)`, per-head output
  RMSNorm, per-head QK-norm, and data-dependent key and value token shift
  `k_t = RMSNorm(α_t k̃_{t-1} + (1 - α_t) k̃_t)` with `α_t = sigmoid(w_kᵀ x_t)` (Eq. 14). The
  ablation of Table 3 shows that QK-norm, output gate, output norm and KV-shift each improve
  perplexity, and the Pro block beats the LLaMA block both with and without a forget gate.
- **Data-dependent versus fixed gates** (§4.5, Appendix D): a data-independent gate `f_t = σ(b_h)`
  or a fixed gate can be initialized from decay times `T_min` and `T_max` to match ALiBi slopes, but
  the data-dependent gate always gives the best loss in the 360M/7.5B setting.

## Architecture

Reference variant: FoX (Pro) with 760M non-embedding parameters and 48B training tokens (Table 4):
24 pre-norm decoder blocks of width 1,536, 24 attention heads of 64 channels, a SwiGLU network with
3,584 hidden channels (4,096 in FoX (LLaMA), which has no output gate) and the vocabulary of GPT-2
with 50,257 tokens, trained on texts of 16,384 tokens. The output layer has its own matrix.

| Stage | Operation | Output shape |
|---|---|---|
| Input | token ids | `[N, T]` |
| Embedding | token table | `[N, T, 1536]` |
| 24 blocks, attention | pre-RMSNorm; FoX (Pro): QK-norm, key/value token shift, forget gate, output norm and gate; residual | `[N, T, 1536]` |
| 24 blocks, MLP | pre-RMSNorm; bias-free SwiGLU with 3,584 hidden units; residual | `[N, T, 1536]` |
| Final norm | RMSNorm (`eps = 1e-6`) | `[N, T, 1536]` |
| Output | linear projection to the 50,257-token vocabulary | `[N, T, 50257]` |

Inside one FoX (Pro) attention layer, `q` is projected and RMS-normalized per head (QK-norm); the
key projection is shifted by a per-head sigmoid gate from the input, then RMS-normalized per head;
the values are shifted with a gate of their own and not normalized. The forget gate is a linear
projection with bias to `heads` scalars; its logsigmoid values are prefix-summed along the sequence
and added as `D_ij = c_i - c_j` to the scaled dot-product scores, with ordinary causal masking. The
attention output is RMS-normalized per head, multiplied by a sigmoid output gate
`g = sigmoid(W_g x)` and projected by the output matrix (Eq. 23). Only the forget gate has a bias.

## Features

- **Causal decoder-only language model:** configurations of 125M (12 layers, width 768), 360M (24
  layers, width 1,024) and 760M (24 layers, width 1,536) non-embedding parameters; all with 64
  channels per head.
- **Context length:** trained at 16,384 tokens on LongCrawl64 and evaluated at contexts up to 65,536
  tokens; how well longer texts work depends on the number of training tokens and the learning rate
  (Figure 5).

- **Attention cost:** still quadratic in sequence length like standard softmax attention; the
  FlashAttention kernel stores the cumulative log gate per head (`L` values) and adds
  `D_ij = c_i - c_j` inside each tile. A later method skips keys whose weight is negligible, see the
  variants.
- **Pre-trained checkpoints:** FoX (Pro), FoX (LLaMA) and all baselines with 760M parameters are on
  Hugging Face.
- **Implementation scope:** the released code supports only multi-head attention (`num_kv_heads` is
  not implemented) and causal masks; left-padded batches and incremental decoding are supported
  through a separate cache API.

## Compute and data

- **Training data:** LongCrawl64, a long-sequence subset of RedPajama-v2 tokenized with the GPT-2
  tokenizer; main runs use 48B tokens (`45 × 2³⁰`) at 16,384 tokens and a 2 × 2³⁰-token held-out set
  at 65,536 tokens. Smaller analyses use 125M/2.7B, 360M/7.5B and 760M/16B settings; a short-context
  experiment trains 340M models on 15B tokens of SlimPajama with 2,048-token inputs.
- **Training cost:** AdamW (`β = (0.9, 0.95)`), weight decay 0.1, gradient clipping 1.0, bf16 mixed
  precision, linear warmup for 256 × 2²⁰ tokens then cosine decay, batch 0.5 × 2²⁰ tokens. The paper
  reports 27k tokens/s for FoX (Pro), 30k for FoX (LLaMA), 30k for Transformer (Pro) and 38k for
  Transformer (LLaMA) on 4 NVIDIA L40S GPUs, and 2.72 × 10⁹ forward FLOPs per token at 16K context
  for all four 760M models.
- **Results (760M/48B, Tables 1-2):** LM-eval-harness average 50.88 for FoX (Pro) against 50.39 for
  Transformer (Pro), and 49.82 for FoX (LLaMA) against 49.09 for Transformer (LLaMA); WikiText
  perplexity 23.04 and LAMBADA perplexity 14.91 for FoX (Pro) against 24.12 and 16.16. On the 14
  LongBench tasks FoX (Pro) performs on par with Transformer (Pro) and better than the recurrent
  baselines.
- **Ablation (Table 3, 360M/7.5B):** FoX (Pro) reaches 6.62 validation perplexity at 16K context
  against 7.49 for Transformer (LLaMA), 6.82 for Transformer (Pro) and 7.40 for FoX (Pro) with
  neither forget gate nor positions; removing QK-norm gives 6.79, output gate 6.86, output norm 6.69
  and KV-shift 6.80; adding RoPE gives 6.63.
- **Short-context SlimPajama (Table 7, 340M/15B/2K):** LM-eval average 43.29 for FoX (Pro) against
  42.74 for Transformer (Pro); FoX (LLaMA) has 41.76 against 41.34 for Transformer (LLaMA), but a
  worse perplexity on LAMBADA.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| FoX (LLaMA) | 2025 | LLaMA pre-norm block with RoPE replaced by the forget gate, no QK-norm, output gate/norm or KV-shift; 757M non-embedding, LM-eval average 49.82 | — |
| Transformer (Pro) | 2025 | FoX (Pro) without the forget gate, using RoPE with `θ = 500000`; 757M non-embedding, LM-eval average 50.39 | [Transformer](transformer.md) |
| Data-independent forget gate | 2025 | `f_t = σ(b_h)` per head, initialized from `T_min`/`T_max` to match ALiBi slopes; fixed gates are ALiBi; worse than the data-dependent gate in all 360M ablations | — |
| FoX with RoPE | 2025 | adds RoPE (`θ = 500000`) to FoX; negligible gain for Pro (6.63 against 6.62) and a small gain for LLaMA | — |
| Adaptive Computation Pruning | 2025 | skips keys and values that the forget gate has made negligible, about 70% of the attention computation; the output hardly changes | — |

## Lineage

- **Predecessors:** [Transformer](transformer.md) (softmax attention and the causal decoder-only
  shape), [LLaMA](llama.md) (the RoPE pre-norm block whose RoPE FoX replaces), ALiBi (Press et al.,
  2021; the fixed-gate special case), linear attention with a forget gate ([RetNet](retnet.md),
  [Gated Linear Attention](gated-linear-attention.md)) and [HGRN2](hgrn.md).
- **Successors:** Adaptive Computation Pruning (COLM 2025), which speeds up the same model.

## Strengths and weaknesses

### Strengths

- Adds only one scalar gate per head and timestep (`d + 1` parameters per head per layer), and the
  log-space form `D_ij = c_i - c_j` fits directly into FlashAttention with an `O(L)` prefix sum
  instead of an `L × L` bias matrix.
- Needs no positional embedding and is better than a Transformer with rotary positions at language
  modeling with long texts.
- Also better on the average of tasks with short texts (50.88 against 50.39).

### Weaknesses

- Attention is still quadratic in the sequence length; fast training needs a kernel of its own, and
  only causal attention is studied.
- A forget gate introduces a recency bias; long-context downstream results are only on par with the
  Transformer on LongBench, and extrapolation varies with learning rate and training tokens (Figure
  5).
- The experiments stop at 760M parameters, 48B tokens and texts of 16K tokens.

## SiNND

```sinnd
import std.nn

layer Shift(y: [N, T, H, C], x: [N, T, D]) -> (z: [N, T, H, C]) {
    """
    Mixes every vector of a head with the one of the token before (paper Eq. 14), with one weight
    per head and token that is read from the input `x`. Before the first token stand zeros.
    """
    a = Unsqueeze(Sigmoid(Linear(x, out=H, use_bias=false)), axis=3)
    z = a .* Pad(y, pads=(0, 1, 0, 0, 0, 0, 0, 0))[:, 0:T] .+ (1.0 - a) .* y
}

layer ForgettingAttention(x: [N, T, D]; heads: int, pro: bool, eps: float) -> (y: [N, T, D]) {
    """
    Forgetting attention (paper Eq. 11 to 13): one forget gate per head and token. The weight of
    an earlier token is multiplied by all gates after it, up to the current token; the sums of
    their logarithms are added to the scores. There are no other positions.

    Args:
        pro: with the parts of FoX (Pro): normalized queries and keys, shifted keys and values, a
            norm per head and a gate for the output.
    """
    let C = D / heads
    q = Rearrange(Linear(x, out=D, use_bias=false), [N, T, (heads, C)], [N, T, heads, C])
    k = Rearrange(Linear(x, out=D, use_bias=false), [N, T, (heads, C)], [N, T, heads, C])
    v = Rearrange(Linear(x, out=D, use_bias=false), [N, T, (heads, C)], [N, T, heads, C])
    if pro {
        k = Shift(k, x)
        v = Shift(v, x)
        # one scale of `C` numbers for all heads, as in the released model
        q = RMSNorm(q, eps=1e-5)
        k = RMSNorm(k, eps=1e-5)
    }
    log_gate = -Softplus(-Linear(x, out=heads))
    past = CumSum(log_gate'; axis=2)                                             # [N, heads, T]
    a = ScaledDotProductAttention(Rearrange(q, [N, T, heads, C], [N, T, (heads, C)]),
                                  Rearrange(k, [N, T, heads, C], [N, T, (heads, C)]),
                                  Rearrange(v, [N, T, heads, C], [N, T, (heads, C)]),
                                  Unsqueeze(past, axis=3) .- Unsqueeze(past, axis=2);
                                  heads, causal=true)
    if pro {
        param scale: [D]
        a = Rearrange(a, [N, T, (heads, C)], [N, T, heads, C])
        a = a ./ sqrt(Mean(a .* a, axes=-1, keepdims=true) + eps)
        a = Rearrange(a, [N, T, heads, C], [N, T, (heads, C)])
        a = a .* scale .* Sigmoid(Linear(x, out=D, use_bias=false))
    }
    y = Linear(a, out=D, use_bias=false)
}

layer Decoder(x: [N, T, D]; layers: int, heads: int, hidden: int, pro: bool, eps: float)
    -> (y: [N, T, D]) {
    """`layers` blocks of forgetting attention and a SwiGLU network, and the final norm."""
    for i in 0:layers {
        x = x + ForgettingAttention(RMSNorm(x; eps); heads, pro, eps)
        x = x + GatedMLP(RMSNorm(x; eps); hidden)
    }
    y = RMSNorm(x; eps)
}

model ForgettingTransformer(@dtype(:int64) ids: [N, T]; vocab: int = 50257, dim: int = 1536,
                            layers: int = 24, heads: int = 24, hidden: int = 3584,
                            pro: bool = true, eps: float = 1e-6) -> (logits: [N, T, vocab]) {
    """
    FoX (Pro) with 760M parameters; `pro=false` and `hidden=4096` give FoX (LLaMA).
    `logits[:, t]` scores the token after `ids[:, t]`.
    """
    param words: [vocab, dim]
    y = Decoder(Gather(words, ids); layers, heads, hidden, pro, eps)
    logits = Linear(y, out=vocab, use_bias=false)
}

model ForgettingTransformerGenerate(@dtype(:int64) prompt: [N, P]; vocab: int = 50257,
                                    dim: int = 1536, layers: int = 24, heads: int = 24,
                                    hidden: int = 3584, pro: bool = true, eps: float = 1e-6,
                                    max_new: int = 128, eos: int = 50256)
    -> (output: [N, P + max_new]) {
    """
    Continues every prompt with the most probable tokens until the end token or by `max_new`
    tokens. The prompts of a batch have the same length.
    """
    param words: [vocab, dim]
    let decoder = Decoder(; layers, heads, hidden, pro, eps)
    let head = Linear(; out=vocab, use_bias=false)
    tokens = Concat(prompt, Expand(arange(eos + 1, start=eos), [N, max_new]), axis=1)
    ended = full([N], false)
    step = arange(P + 1, start=P)
    while !All(ended), max=max_new {
        # the causal decoder reads the whole text again instead of keeping its states
        y = Gather(decoder(Gather(words, tokens)), step[0] - 1, axis=1)
        token = Where(ended, eos, ArgMax(head(y), axis=-1))
        tokens = Where(arange(P + max_new) .== step, Unsqueeze(token, axis=1), tokens)
        ended = ended .| (token .== eos)
        step = step + 1
    }
    output = tokens
}
```

- **Fidelity:** faithful to the released models: FoX (Pro) by default, FoX (LLaMA) with `pro=false`
  and `hidden=4096`. All heads share one scale for the normalized queries and one for the keys,
  which the authors call an accident without effect on the quality; Appendix A of the paper has a
  scale per head. Left out: padding, caches and states for generation, sampling and the tokenizer.
- **Memory:** the block adds the sums of the log gates to the scores as one matrix per head. The
  released kernel computes them piece by piece and never stores this matrix.
- **Checked:** with the released weights the scores for a text of 170 tokens differ by at most
  3.1e-4 (range -22 to 33) for FoX (Pro) and 3.2e-5 (range -29 to 38) for FoX (LLaMA) from a
  transcription of the official code, with the same most probable token everywhere, and the
  generated texts are equal. On four pieces of WikiText-103 the transcription gives FoX (LLaMA) a
  perplexity 1.12 times that of FoX (Pro); in Table 1 the factor is 1.15.
- **Parameters:** 836,636,736, as in the released file: 759,441,984 and the token table, which the
  paper does not count. FoX (LLaMA) has 834,827,328.
- **Std ops:** `Unsqueeze`, `Sigmoid`, `Linear`, `Pad`, `Rearrange`, `RMSNorm`, `Softplus`,
  `CumSum`, `ScaledDotProductAttention`, `sqrt`, `Mean`, `GatedMLP`, `Gather`, `Concat`, `Expand`,
  `arange`, `full`, `All`, `Where`, `ArgMax`.
- **Local layers:** `Shift`, `ForgettingAttention` and `Decoder`.
- **ONNX:** both models export with `sinnd-onnx`: `ForgettingTransformer` has 1,507 nodes and
  `ForgettingTransformerGenerate` 24 around one `Loop`. The weights exceed the 2 GiB of a protobuf
  file and need `--external-data`.

## References

- **Paper:** Zhixuan Lin, Evgenii Nikishin, Xu Owen He, Aaron Courville, "Forgetting Transformer:
  Softmax Attention with a Forget Gate", ICLR 2025. <https://arxiv.org/abs/2503.02130>
- **Code:** <https://github.com/zhixuan-lin/forgetting-transformer>
- **Reference implementation:** released models
  <https://huggingface.co/zhixuan-lin/fox-pro-760m-longcrawl64-48b> and
  <https://huggingface.co/zhixuan-lin/fox-llama-760m-longcrawl64-48b>
- **Further reading:** Zhixuan Lin, Johan Obando-Ceron, Xu Owen He, Aaron Courville, "Adaptive
  Computation Pruning for the Forgetting Transformer", COLM 2025 <https://arxiv.org/abs/2504.06949>;
  Ofir Press, Noah A. Smith, Mike Lewis, "Train Short, Test Long: Attention with Linear Biases
  Enables Input Length Extrapolation", ICLR 2022 <https://arxiv.org/abs/2108.12409>
