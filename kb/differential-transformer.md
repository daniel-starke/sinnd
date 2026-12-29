---
name: Differential Transformer
aliases: [DIFF Transformer]
authors: [Tianzhu Ye, Li Dong, Yuqing Xia, Yutao Sun, Yi Zhu, et al.]
organization: [Microsoft Research, Tsinghua University]
published: 2024-10-07
venue: ICLR 2025
field: language
fields: [sequence]
tags: [transformer, decoder-only, attention, differential-attention, noise-canceling, long-context, language-model, autoregressive, rmsnorm, swiglu]
parameters:
  DIFF-3B: 3.48B
  830M: 830M
  1.4B: 1.4B
  2.8B: 2.8B
  6.8B: 6.8B
  13.1B: 13.1B
license: MIT
sinnd: faithful
---

# Differential Transformer

Differential Transformer (DIFF Transformer) replaces the softmax attention of a Transformer decoder
with *differential attention*: the difference between two softmax attention maps computed from split
query and key halves and sharing one doubled value vector per head. The subtraction cancels the
common attention noise that ordinary softmax attention spreads over irrelevant tokens, leaving
sparser attention. With the same number of parameters it is better than a Transformer at language
modeling, at finding facts in texts of up to 64K tokens and at staying with the facts of the
context; to reach the same loss it needs about 65% of the parameters or training tokens.

## Purpose and applications

Softmax attention always assigns some probability to every token in the context, so a large part of
its mass goes to irrelevant context (attention noise). This hurts key-information retrieval in long
prompts, encourages hallucination when the answer is present in the context, and makes in-context
learning sensitive to the order of demonstrations.

Differential attention keeps ordinary causal softmax attention and computes two of them, then
subtracts one from the other. It is a drop-in replacement for multi-head attention: the same
projections and value width are split into two query/key sets and one doubled value per head, so
parameter count and computational complexity stay aligned with a standard Transformer that has twice
as many heads. The intended uses are pre-training decoder language models, long-context retrieval,
and contexts where reliable attribution to the prompt matters (summarization and question
answering). The paper also observes smaller activation outliers, which helps low-bit quantization.

## Key innovations

- **Differential attention** (Section 2.1, Eq. 1): with `[Q1; Q2] = X W_Q` and `[K1; K2] = X W_K`,
  each head computes `(softmax(Q1 K1' / sqrt(d)) - lambda softmax(Q2 K2' / sqrt(d))) V`, where `V`
  has width `2 d` per head. Both softmax maps share the same value; the second is subtracted from
  the first, canceling their common-mode "attention noise" like a differential amplifier or
  noise-canceling headphones in electrical engineering.
- **Re-parameterized lambda** (Eq. 2): the scalar weight is defined through four learned vectors of
  the head dimension,
  `lambda = exp(lambda_q1 . lambda_k1) - exp(lambda_q2 . lambda_k2) + lambda_init`, with one lambda
  per layer shared by all heads. `lambda_init` follows `0.8 - 0.6 * exp(-0.3 * (l - 1))` for layer
  `l`; an ablation with constant `lambda_init = 0.8` or `0.5` changes validation loss only slightly.
- **Headwise normalization and head count** (Eq. 3): each head of width `2 d` is RMS-normalized
  before concatenation, then scaled by the fixed factor `(1 - lambda_init)` before the output
  projection. The paper draws this as `GroupNorm` to emphasize that each head is normalized
  independently; without it training is less stable because heads have different statistics. The
  head count is halved, `h = d_model / (2 d)`, so every layer keeps the parameter count, width and
  FLOPs of a standard Transformer with twice the heads of dimension `d`.

## Architecture

Reference variant: DIFF-3B of Section 3.1 and Table 9, 28 pre-RMSNorm decoder layers of width 3,072
with 12 differential heads of head dimension 128, a SwiGLU feed-forward network of 8,192 channels, a
100,288-token vocabulary for tiktoken `cl100k_base`, trained on texts of 4,096 tokens.

| Stage | Operation | Output shape |
|---|---|---|
| Input | token ids | `[N, T]` |
| Embedding | 100,288 x 3,072 token table | `[N, T, 3072]` |
| 28 blocks, attention | pre-RMSNorm; 12 differential heads: q, k, v each 3,072-wide bias-free linear; q and k split into two 128-channel halves per head and rotated with interleaved RoPE; two causal attention maps sharing the 256-wide value; `A1 - lambda A2`; RMSNorm over the 256 channels of each head and scale `1 - lambda_init`; output projection; residual | `[N, T, 3072]` |
| 28 blocks, feed-forward | pre-RMSNorm; bias-free SwiGLU 3,072 -> 8,192 gate and up -> 3,072 down; residual | `[N, T, 3072]` |
| Final norm | RMSNorm (`eps = 1e-5`) | `[N, T, 3072]` |
| Output | product with the transposed token table | `[N, T, 100288]` |

Inside one attention layer, `q`, `k` and `v` each project the 3,072-wide input to 3,072 channels.
Per head, `q` and `k` hold two 128-channel sub-vectors (`Q1, Q2` and `K1, K2`) and `v` holds 256
channels. Queries and keys are rotated with interleaved RoPE (`theta = 10000`); values are not. The
two causal attention maps are computed from `(Q1, K1)` and `(Q2, K2)` with scale `1 / sqrt(128)` and
share the same value, so the output is `A1 V - lambda A2 V`. The scalar `lambda` is shared by all 12
heads of a layer and built from four learned 128-vectors:
`exp(lambda_q1 . lambda_k1) - exp(lambda_q2 . lambda_k2) + lambda_init`, where `lambda_init` is
`0.8 - 0.6 * exp(-0.3 * (l - 1))` for layer `l`. The 256 output channels of each head pass through
an RMSNorm (`eps = 1e-5`, one shared 256-weight scale) and are multiplied by `1 - lambda_init`; the
heads are concatenated to 3,072 channels and projected by the output weight. No linear layer has a
bias.

## Features

- **Decoder-only causal language model** with 4,096-token training inputs; a 64K-context variant is
  obtained by continuing training of the 3B checkpoint for 1.5B tokens with learning rate 8e-5 and
  RoPE `theta` raised to 640,000.
- **Drop-in attention replacement:** the standard `q`, `k`, `v`, `o` matrices keep the same total
  width and FLOPs as a baseline Transformer with twice as many heads; per layer it adds four
  `head_dim` lambda vectors, one headwise RMSNorm of width `2 d`, and the subtraction.
  FlashAttention can serve both softmax maps (the official code includes a two-call form for
  FlashAttention 2 and a form for kernels with different QK and V dimensions).
- **Sparser attention with measurable effects:** in a retrieval task the share of the attention on
  the answer rises from 0.03-0.09 to 0.27-0.40, that on noise falls from 0.49-0.54 to 0.01-0.02
  (Table 3).
- **Lower activation outliers:** the largest attention-logit activation drops from 318.0 to 38.8 and
  the largest hidden-state activation from 3,608.6 to 1,688.2 (Table 5); the paper reports a 4-bit
  DIFF Transformer at the accuracy of a 6-bit Transformer and about 25% above a 4-bit Transformer on
  HellaSwag.
- **Throughput:** on H100-80GB, forward plus backward throughput is 9% lower at 3B / 2K context, 12%
  lower at 3B / 4K and 6% lower at 13B / 2K; prefill throughput is 9%, 10% and 5% lower (Table 7).
- **No official weights:** the authors released the attention layer only (plain PyTorch and two
  forms with FlashAttention, MIT). Hugging Face `transformers` has a whole model, `DiffLlama`, for
  which others published weights, such as DiffLlama-1B for Japanese.

## Compute and data

- **3B training (Section 3.1):** 1T tokens with the corpus and recipe following StableLM-3B-4E1T,
  tiktoken `cl100k_base`, sequence length 4,096, batch size 4M tokens, AdamW with `beta = (0.9,
  0.95)`, peak learning rate 3.2e-4 with 1,000 warm-up steps and linear decay to 1.28e-5, weight
  decay 0.1 and dropout 0.0.
- **Scaling suite (Appendix E, Table 10):** 830M, 1.4B, 2.8B, 6.8B and 13.1B models trained for 40K
  steps (10B tokens), sequence length 2,048, batch size 0.25M tokens, weight decay 0.05, 375 warm-up
  steps, learning rate 1.5e-4 for 830M-2.8B and 7.5e-5 for 6.8B-13.1B. The Transformers compared
  with have twice the heads.
- **Scaling results:** DIFF Transformer requires about 65% of the model size or training tokens of a
  Transformer for the same loss. On the fitted curves, a 6.8B DIFF model matches an 11B Transformer
  using 62.2% of parameters, a 7.8B DIFF model matches a 13.1B Transformer using 59.5%, and 160B
  training tokens match 251B Transformer tokens (63.7%).
- **Zero-shot results (Table 1):** DIFF-3B at 1T tokens averages 60.6 on ARC-C, ARC-E, BoolQ,
  HellaSwag, OBQA, PIQA and WinoGrande (37.8, 72.9, 69.0, 71.4, 29.0, 76.8, 67.1), against 57.5 for
  OpenLLaMA-3B-v2 and 56.8 for StableLM-base-alpha-3B-v2. In the matched 350B-token comparison of
  Appendix B, DIFF-3B scores 56.2 zero-shot and 58.0 five-shot against 55.4 and 56.4 for the matched
  Transformer; it loses zero-shot BoolQ (60.1 against 62.9).
- **Long-context retrieval (Table 2):** with 1, 2, 4 and 6 needles at 4K context, DIFF scores 1.00 /
  0.92 / 0.84 / 0.85 against 1.00 / 0.85 / 0.62 / 0.55 for the Transformer. With contexts of 64K
  tokens and eight needles it finds one at a quarter of the text in 88% of the cases, the
  Transformer in 12%.
- **Contextual hallucination (Table 4, GPT-4o binary judgments):** free-of-hallucination accuracy on
  XSum / CNN-DM / MultiNews is 0.53 / 0.41 / 0.61 for DIFF against 0.44 / 0.32 / 0.42 for the
  Transformer, and on Qasper / HotpotQA / 2WikiMQA 0.39 / 0.46 / 0.36 against 0.28 / 0.36 / 0.29.
- **In-context learning and math:** with permutation of demonstration order on TREC, DIFF has a much
  smaller best-to-worst accuracy margin than the Transformer. After 20B additional tokens of
  synthetic math data, DIFF leads by 11.3% average accuracy over eight math datasets; after o1-style
  SFT on 89K filtered OpenThoughts-114K-Math samples it gains 7.5% average accuracy and generates
  reasoning traces of 6,144 tokens on average against 6,913 for the Transformer.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Scaling series 830M-13.1B | 2024 | Table 10 sizes: hidden 1536/2048/2560/4096/5120, layers 24/24/32/32/40, heads 8/8/10/16/20; 10B tokens at 2K context | — |
| 64K length extension | 2024 | 3B checkpoint continued for 1.5B tokens with learning rate 8e-5 and RoPE theta 640,000; used for retrieval, in-context and math experiments | — |
| Grouped keys and values | 2024 | option of the official code: several heads share keys and values (`kv_heads` in the block) | — |
| Constant lambda initialization | 2024 | `lambda_init = 0.8` or `0.5` for every layer instead of `0.8 - 0.6 exp(-0.3 (l - 1))`; validation loss changes by 0.001-0.003 in the 1.4B ablation | — |
| Transformer (LLaMA-style baseline) | 2024 | the matched baseline has twice the heads (24 at 3B width), pre-RMSNorm, SwiGLU and bias-free projections; no differential attention | [Transformer](transformer.md) |
| Linear Transformer / Performer | 2020 | replaces softmax by a linear kernel with a constant state; DIFF keeps exact causal softmax attention and adds a second, subtracted map | [Linear Transformer](linear-transformer.md) |
| DiffLlama | 2025 | model in Hugging Face `transformers`: the same block, but the norm of the heads has no learned scale | — |

## Lineage

- **Predecessors:** the [Transformer](transformer.md) decoder (multi-head causal attention);
  [LLaMA](llama.md) (pre-RMSNorm, SwiGLU, bias-free projections and rotary positions adopted in
  Section 2.2); and StableLM-3B-4E1T (training recipe).
- **Successors:** DiffLlama in Hugging Face `transformers`.

## Strengths and weaknesses

### Strengths

- With about 65% of the parameters or training tokens the same loss as a Transformer.
- Markedly better long-context key retrieval and lower contextual hallucination, with attention
  scores moving from noise to the answer span (Table 3).
- Simple, kernel-friendly operator: two ordinary causal softmax attention calls over split Q/K and
  one shared doubled V, so FlashAttention applies.
- Lower activation outliers (attention logits 38.8 against 318.0), which helps quantization.
- More robust in-context learning across demonstration orderings, and reasoning traces with about
  7.5% average accuracy gain after o1-style distillation.

### Weaknesses

- It has half as many heads at the same size; the authors advise to use at least 8, the smallest
  number in the paper.
- It depends on the norm of the heads: without it the validation loss of the 1.4B model rises from
  3.062 to 3.122, above the 3.087 of the Transformer (Table 6).
- The cost still grows with the square of the length, and the throughput is 5 to 12% lower than that
  of a Transformer.
- No official model code and weights besides the attention layer; the stated size of the 3B model,
  about 2.8B parameters, does not fit its hyper-parameters.

## SiNND

```sinnd
import std.nn

layer DifferentialAttention(x: [N, T, D]; heads: int, kv_heads: int, depth: int, theta: float,
                            eps: float) -> (y: [N, T, D]) {
    """
    Multi-head differential attention (paper Eq. 1 to 3). Every head has two sets of queries and
    keys of `C` channels and one set of values of `2C`. The second attention map, times `strength`,
    is subtracted from the first, which removes what both have in common. All heads of a layer
    share `strength`, whose start value grows with the depth of the layer.
    """
    let C = D / heads / 2
    let KV = 2 * kv_heads * C
    let start = 0.8 - 0.6 * exp(-0.3 * depth)
    param q1: [C]
    param k1: [C]
    param q2: [C]
    param k2: [C]
    q = Linear(x, out=D, use_bias=false)
    k = Linear(x, out=KV, use_bias=false)
    v = Linear(x, out=KV, use_bias=false)
    (c, s) = RotaryCache(Expand(arange(T, step=1.0), [N, T]); dim=C, theta)
    q = RotaryEmbedding(q, c, s; heads=2 * heads, interleaved=true)
    k = RotaryEmbedding(k, c, s; heads=2 * kv_heads, interleaved=true)
    let two = 2
    q = Rearrange(q, [N, T, (heads, two, C)], [N, T, two, (heads, C)])
    k = Rearrange(k, [N, T, (kv_heads, two, C)], [N, T, two, (kv_heads, C)])
    first = ScaledDotProductAttention(q[:, :, 0], k[:, :, 0], v; heads, kv_heads, causal=true)
    second = ScaledDotProductAttention(q[:, :, 1], k[:, :, 1], v; heads, kv_heads, causal=true)
    strength = exp(Sum(q1 .* k1)) - exp(Sum(q2 .* k2)) + start
    let W = 2 * C
    o = Rearrange(first - strength .* second, [N, T, (heads, W)], [N, T, heads, W])
    o = RMSNorm(o; eps) * (1.0 - start)
    y = Linear(Rearrange(o, [N, T, heads, W], [N, T, (heads, W)]), out=D, use_bias=false)
}

layer Decoder(x: [N, T, D]; layers: int, heads: int, kv_heads: int, hidden: int, theta: float,
              eps: float) -> (y: [N, T, D]) {
    """`layers` blocks of differential attention and a SwiGLU network, and the final norm."""
    for i in 0:layers {
        x = x + DifferentialAttention(RMSNorm(x; eps); heads, kv_heads, depth=i, theta, eps)
        x = x + GatedMLP(RMSNorm(x; eps); hidden)
    }
    y = RMSNorm(x; eps)
}

model DifferentialTransformer(@dtype(:int64) ids: [N, T]; vocab: int = 100288, dim: int = 3072,
                              layers: int = 28, heads: int = 12, kv_heads: int = heads,
                              hidden: int = 8192, theta: float = 10000.0, eps: float = 1e-5)
    -> (logits: [N, T, vocab]) {
    """
    DIFF-3B (paper Table 9). `logits[:, t]` scores the token after `ids[:, t]`. The output layer
    is the token table.

    Args:
        heads: heads with two attention maps each, half as many as in a usual Transformer.
        kv_heads: heads of the keys and values, shared by groups of `heads / kv_heads` heads.
    """
    param words: [vocab, dim]
    y = Decoder(Gather(words, ids); layers, heads, kv_heads, hidden, theta, eps)
    logits = y * words'
}

model DifferentialTransformerGenerate(@dtype(:int64) prompt: [N, P]; vocab: int = 100288,
                                      dim: int = 3072, layers: int = 28, heads: int = 12,
                                      kv_heads: int = heads, hidden: int = 8192,
                                      theta: float = 10000.0, eps: float = 1e-5,
                                      max_new: int = 128, eos: int = 100257)
    -> (output: [N, P + max_new]) {
    """
    Continues every prompt with the most probable tokens until the end token or by `max_new`
    tokens. The prompts of a batch have the same length.
    """
    param words: [vocab, dim]
    let decoder = Decoder(; layers, heads, kv_heads, hidden, theta, eps)
    tokens = Concat(prompt, Expand(arange(eos + 1, start=eos), [N, max_new]), axis=1)
    ended = full([N], false)
    step = arange(P + 1, start=P)
    while !All(ended), max=max_new {
        # the causal decoder reads the whole text again instead of keeping its states
        y = Gather(decoder(Gather(words, tokens)), step[0] - 1, axis=1)
        token = Where(ended, eos, ArgMax(y * words', axis=-1))
        tokens = Where(arange(P + max_new) .== step, Unsqueeze(token, axis=1), tokens)
        ended = ended .| (token .== eos)
        step = step + 1
    }
    output = tokens
}
```

- **Fidelity:** faithful to the official attention layer and to Equations 4 and 5 at the size of
  DIFF-3B (Table 9). Left out: caches for generation, sampling and the tokenizer.
- **Output layer:** the paper does not say whether it has its own matrix. The sizes of Table 10 fit
  only with the token table: its five models have 833M, 1.41B, 2.77B, 6.85B and 13.1B parameters.
- **Checked:** the authors released no weights. With random weights at small sizes the scores differ
  by at most 1.3e-5 (range -5 to 6) from `DiffLlama` of `transformers`, with and without shared keys
  and values, with the same generated tokens, and by at most 7.6e-6 from a transcription of the
  official layer with learned scales in the norm. With the weights of DiffLlama-1B, a model by
  others that has its own output matrix, they differ by at most 0.021 (range -101 to 227) with the
  same most probable token everywhere.
- **Parameters:** 3,479,175,168: 28 blocks of 113,253,120, token table 308,084,736 and the last
  norm. The paper states about 2.8B for this model, which its hyper-parameters do not give.
- **Std ops:** `Linear`, `RotaryCache`, `Expand`, `arange`, `RotaryEmbedding`, `Rearrange`,
  `ScaledDotProductAttention`, `exp`, `Sum`, `RMSNorm`, `GatedMLP`, `Gather`, `Concat`, `full`,
  `All`, `Where`, `ArgMax`, `Unsqueeze`.
- **Local layers:** `DifferentialAttention` and `Decoder`.
- **ONNX:** both models export with `sinnd-onnx`: `DifferentialTransformer` has 1,618 nodes and
  `DifferentialTransformerGenerate` 24 around one `Loop`. The weights exceed the 2 GiB of a protobuf
  file and need `--external-data`.

## References

- **Paper:** Tianzhu Ye, Li Dong, Yuqing Xia, Yutao Sun, Yi Zhu, Gao Huang, Furu Wei, "Differential
  Transformer", ICLR 2025. <https://arxiv.org/abs/2410.05258>
- **Code:** <https://github.com/microsoft/unilm/tree/master/Diff-Transformer> (attention layer)
- **Reference implementation:** `DiffLlamaForCausalLM` in Hugging Face `transformers`; weights by
  others <https://huggingface.co/kajuma/DiffLlama-1B>
