---
name: HGRN
aliases: [Hierarchically Gated Recurrent Neural Network, HGRN2]
authors: [Zhen Qin, Songlin Yang, Yiran Zhong]
organization: [OpenNLPLab, Shanghai AI Laboratory, Massachusetts Institute of Technology]
published: 2023-11-08
venue: NeurIPS 2023
field: sequence
fields: [language, vision/classification]
tags: [linear-rnn, gated, recurrence, hierarchical-decay, lower-bound, state-expansion, matrix-state, linear-time, constant-memory, language-model, decoder, long-context]
parameters:
  HGRN-150M: 146.1M
  HGRN-355M: 351.7M
  HGRN-1B: 975.7M
  HGRN2-1.3B: 1.36B
  HGRN2-2.7B: 2.70B
license: Apache-2.0 (HGRN weights), MIT (HGRN2 weights and code)
sinnd: faithful
---

# HGRN

HGRN (Hierarchically Gated Recurrent Neural Network) is a linear RNN whose forget gates have learned
lower bounds that increase from the first to the last layer, so lower layers model short-term
dependencies and upper layers keep long-term ones. HGRN2 drops the complex numbers of HGRN and
expands the vector state into a matrix per head, which makes it a variant of gated linear attention
that trains with the same fast algorithm.

## Purpose and applications

Recurrent models train in linear time and decode with constant memory, but their forget gates have
to stay near one to keep information for long, where the sigmoid is flat and gradients vanish; nor
does anything tell lower layers to forget faster than upper ones. HGRN adds a learned lower bound to
the forget gate of each layer, which does not depend on the input. The bounds come from one
parameter matrix by a cumulative softmax over the layers, so they push the part of the gate that
depends on the input away from saturation and give the layers different time scales. The recurrence
uses complex numbers with one learned rotation angle per channel, which encodes relative positions
like a rotary embedding.

HGRN's state is still a vector per layer, which limits associative recall. HGRN2 makes the state a
matrix: the input gate and the input vector form an outer product and the output gate multiplies the
state as a vector, which is the recurrent form of linear attention. The state grows to `128 x 128`
per head without more parameters. The papers use both versions for language models and, in place of
attention, for image classification.

## Key innovations

- **Layerwise lower bounds on the forget gate** (HGRN Section 3.2): one parameter matrix `Gamma` of
  shape `[layers, d]` gives bounds
  `gamma_k = cumsum(softmax(Gamma, dim=0))_k - softmax(Gamma, dim=0)_0`, so the first layer has
  bound zero and the highest layer stays below one. The forget gate is
  `lambda_t = gamma_k + (1 - gamma_k) * mu_t` with a sigmoid gate `mu_t`, and the input gate is
  `1 - lambda_t`. The increase from layer to layer matters: the perplexity on WikiText-103 is 24.71
  without a lower bound, 24.60 or 24.63 with a random or a decreasing bound, 27.70 with the bound
  alone, and 24.14 with the full gate (Table 10).
- **Complex-valued recurrence with a shared phase** (HGRN Sections 3.2-3.3):
  `h_t = lambda_t exp(i theta) h_{t-1} + (1 - lambda_t) c_t` with a data-independent learnable angle
  `theta` initialized as in RoPE; the input is produced by two SiLU projections for its real and
  imaginary parts. Written as a matrix over all tokens, this is a cumulative decay times a rotation
  that depends on the distance only. Without the rotation the perplexity on WikiText-103 rises from
  24.14 to 25.34, with an angle that depends on the input to 28.74 (Table 11).
- **State expansion through the outer product** (HGRN2 Section 3.2): a real HGRN with a state of 2d
  values is slightly better than the complex one (24.04 against 24.14, Table 1), so the benefit of
  complex numbers is the size of the state. It then replaces the elementwise product by
  `h_t = h_{t-1} Diag(f_t) + i_t outer (1 - f_t)`, `h_t` in `R^{d x d}`, and the output gate
  multiplication by `y_t = h_t o_t`. With `H` heads of `d_h = d / H` channels the state has
  `d * d_h` values instead of `d` without more parameters. Beyond 128 channels per head the gain
  gets small (Figure 2).
- **HGRN2 as a reparameterized gated linear attention** (HGRN2 Table 4): the recurrence is identical
  to GLA with query `q = o`, key `k = 1 - f`, value `v = i` and per-key-channel log decay `log f`.
  The key follows from the forget gate, and there is no second gate after the normalization, which
  saves parameters. HGRN2 trains with the chunkwise algorithm of GLA.

## Architecture

Reference variants: the released HGRN-150M with 14 blocks of width 768, and the released HGRN2 1.3B
with 24 blocks of width 2,048 and 16 heads of 128 channels.

| Stage | HGRN-150M | HGRN2 1.3B |
|---|---|---|
| Input | token ids, 50,272 tokens (GPT-2 tokenizer), `[N, T]` | token ids, 32,000 tokens (Mistral tokenizer), `[N, T]` |
| Embedding | learned table times `√768`, shared with the output, `[N, T, 768]` | learned table, `[N, T, 2048]` |
| Blocks: input | layer norm; `c` = SiLU of a linear map to 768 complex numbers | RMS norm; `i` = linear map to `[N, T, 16, 128]` |
| Forget gate | `f = γ + (1 - γ) sigmoid(..)`, `[N, T, 768]` | the same, `[N, T, 16, 128]` |
| Recurrence | `h_t = f_t exp(iθ) h_t-1 + (1 - f_t) c_t`, state `[N, 2, 768]` | `S_t = diag(f_t) S_t-1 + (1 - f_t)ᵀ i_t`, state `[N, 16, 128, 128]` |
| Output gate | layer norm of real and imaginary part, times SiLU of a linear map to 1,536 | `y_t = o_t S_t` with `o` = SiLU of a linear map, then RMS norm |
| Projection | linear 1,536 → 768, residual | linear 2,048 → 2,048, residual |
| Feed-forward | layer norm; SwiGLU 768 → 1,536 → 768, residual | RMS norm; SwiGLU 2,048 → 5,632 → 2,048, residual |
| Output | layer norm, product with the token table, `[N, T, 50272]` | RMS norm, linear, `[N, T, 32000]` |

The lower bounds `γ` of all layers come from one table with a row per layer:
`γ_k = cumsum(softmax(Γ))_k - softmax(Γ)_0`, with the softmax over the layers. The bound of the
first layer is 0. No projection has a bias.

The released code differs from the papers: the output gate of HGRN is SiLU instead of a sigmoid and
is applied after the norm, and HGRN2 applies SiLU to the output gate instead of the input. FLA
divides the output gate of HGRN2 by `√128`, which the norm after the recurrence removes.

## Features

- **Constant-state decoding:** a layer of HGRN-150M keeps 1,536 numbers, a layer of HGRN2 1.3B one
  `128 x 128` matrix per head, 262,144 numbers; 24 layers need 24 MiB in 32 bits, however long the
  text is.
- **Modalities:** language models; image classification with HGRN blocks in place of the layers of
  DeiT; the Long Range Arena with long sequences of bytes and pixels.
- **No positional encoding:** the recurrence supplies the order; HGRN also has its rotation angles,
  which start with the values of RoPE. Trained on 512 tokens, HGRN keeps its perplexity on longer
  texts (24.85 at 512 and 23.62 at 5,120 tokens), while that of the Transformer rises from 24.78 to
  270.93 (Table 14).
- **Released checkpoints:** HGRN-150M, HGRN-355M and HGRN-1B of the authors (146,065,920,
  351,688,704 and 975,702,016 parameters), trained on the Pile; `fla-hub/hgrn2-1.3B-100B`
  (1,364,396,032) and `fla-hub/hgrn2-2.7B-100B` (2,701,724,160), trained on 100B tokens of
  SlimPajama; and `fla-hub/hgrn-1.3B-100B` and `fla-hub/hgrn-2.7B-100B`, a version of HGRN without
  complex numbers.
- **Implementation:** the package `hgru-pytorch` has a CUDA kernel for the recurrence of HGRN; HGRN2
  is part of Flash Linear Attention (FLA) and uses the kernels of GLA.

## Compute and data

- **HGRN training:** models of 44M and 125M parameters on WikiText-103; 1B models on 10B tokens of
  the Pile (sequences of 1,024, batch 96, 100k updates, learning rate 5e-4); 150M, 350M and 1B
  models on 100B tokens of the Pile; the Long Range Arena; ImageNet-1k in the sizes of DeiT-Tiny and
  DeiT-Small; on 8 A100 GPUs.
- **HGRN2 training:** a 44M model on WikiText-103 (50k updates with Adam, peak learning rate 5e-4,
  weight decay 0.1); 1.3B and 2.7B models on 100B tokens of SlimPajama with FLA; models of 0.15B,
  0.385B, 1B and 2.9B with 15, 26, 18 and 36 layers on the Pile (sequences of 2,048, learning rate
  3e-4, on 8, 8, 16 and 64 GPUs, Table 13) with 100B and 300B tokens; ImageNet-1k for 300 epochs
  with AdamW (Table 12).
- **HGRN results:** WikiText-103 44M validation/test perplexity 24.14/24.82 (46.25M parameters,
  Transformer 24.40/24.78); at 125M a perplexity of 18.6, as the Transformer; on the Pile, 1B after
  10B tokens, 4.14 (Transformer 4.56, LRU 5.07); LRA average 86.91 (Text 88.14, Retrieval 94.23,
  Path-X 97.50); ImageNet top-1 74.40 at DeiT-Tiny and 80.09 at DeiT-Small; commonsense average on
  seven tasks 43.94 / 45.80 / 49.19 at 0.15B / 0.35B / 1B (Table 4) and SuperGLUE average 45.07 /
  46.74 / 45.60.
- **HGRN2 results:** WikiText-103 44M validation/test perplexity 23.10/23.73 (44.66M parameters,
  HGRN1 24.14/24.82, Mamba 22.58/23.19); SlimPajama 100B at 1.3B: LAMBADA 11.8 PPL, WikiText 16.9
  PPL, zero-shot average 51.9 (GLA 15.4, 17.6, 50.4; RetNet 15.4, 17.3, 50.6; Mamba 16.5, 18.2,
  49.8; Transformer++ 15.3, 17.1, 50.5); at 2.7B: 8.8, 14.6, 55.4 (GLA 12.4, 15.5, 53.5;
  Transformer++ 10.7, 15.2, 53.8); Pile 100B commonsense average 42.15/46.47/50.84 at 150M/390M/1B
  against HGRN1 41.27/43.60/47.61 (Table 7); Pile 300B average 49.55 at 1B (Mamba 49.45, OPT 1.3B
  50.82), 54.98 at 3B (Llama 3B 53.93, Mamba 3B 55.31) and 58.12 at 7B (Llama 7B 56.57); SCROLLS
  average 15.4 at 3B (Mamba 14.7, Llama 13.9) and 13.5 at 7B (Llama 14.6); LRA average 87.66;
  ImageNet top-1 75.39 at DeiT-Tiny (6.1M) and 80.12 at DeiT-Small (23.8M).

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| HGRN-355M / 1B | 2023 | Larger sizes of HGRN | — |
| HGRN (FLA) | 2024 | HGRN without complex numbers, with RMS norms | — |
| HGRN2 | 2024 | State of a matrix per head instead of a complex vector (second model of the block) | — |
| HGRN2 2.7B | 2024 | Width 2,560, 32 layers | — |
| Gated Linear Attention | 2023 | Recurrence of HGRN2 with free keys, a gate after the normalization and no lower bounds | [Gated Linear Attention](gated-linear-attention.md) |

## Lineage

- **Predecessors:** [Linear Transformer](linear-transformer.md) (linear attention and its recurrent
  matrix state), [RWKV](rwkv.md) and [Linear Recurrent Unit](linear-recurrent-unit.md) (linear
  recurrences per channel, the latter also complex), [LSTM](lstm.md) and [GRU](gru.md) (gates),
  ON-LSTM (cumulative softmax, there within a layer), and for HGRN2
  [Gated Linear Attention](gated-linear-attention.md) (recurrence with a matrix state and its
  training algorithm).
- **Successors:** HGRN2; later layers with a matrix state and a decay that depends on the token,
  such as [Gated DeltaNet](gated-deltanet.md), compare against it. [Minimal RNN](min-rnn.md) is a
  small linear RNN of the same kind.

## Strengths and weaknesses

### Strengths

- The lower bounds cost only one number per layer and channel (49,152 in the 1.3B model) and give
  every layer its own time scale. Without them two tasks of the Long Range Arena are not learned at
  all (Table 13).
- HGRN2 beats GLA, RetNet, Mamba and the Transformer on SlimPajama in perplexity and average
  accuracy at 1.3B and 2.7B, with fewer parameters per layer than GLA.
- Training in linear time and decoding with constant memory; HGRN2 can use the fast kernels of GLA.
- HGRN is good on very different data: language, the Long Range Arena (average 86.91) and images.

### Weaknesses

- The vector state of HGRN limits what it can recall; HGRN2 is better in all tests of associative
  recall (Figure 3), but needs a state 128 times the width.
- On long texts HGRN2 is behind Transformers: at 7B it reaches 13.5 on SCROLLS against 14.6 for
  Llama, and at 3B it finds facts in 16K tokens less reliably.
- Mamba is slightly better than HGRN2 on WikiText-103 (22.58 against 23.10) and at 3B on the Pile
  (average 55.31 against 54.98).
- Papers and released code differ in the gates, so weights only fit the code they were trained with.

## SiNND

```sinnd
import std.nn

layer HGRU(x: [N, T, D], bound: [D], memory: [N, P, D]) -> (y: [N, T, D], last: [N, P, D]) {
    """
    Gated linear recurrence of HGRN (Eq. 2) over complex numbers, whose real and imaginary parts
    are the `P = 2` rows of `memory`: `h_t = λ_t exp(iθ) h_t-1 + (1 - λ_t) c_t`. The forget gate
    `λ` is at least `bound`, and the learned angle `θ` turns every channel by a fixed amount per
    token.
    """
    assert P == 2, "`memory` holds the real and the imaginary part"
    param angle: [D]
    c = SiLU(Linear(x, out=P * D, use_bias=false))
    c = Rearrange(c, [N, T, (D, P)], [N, T, P, D])
    gate = SiLU(Linear(x, out=P * D, use_bias=false))
    forget = bound .+ (1.0 - bound) .* Sigmoid(Linear(x, out=D, use_bias=false))
    states = scan (c_t, forget_t) in (c, forget), axis=1 {
        real = cos(angle) .* memory[:, 0] - sin(angle) .* memory[:, 1]
        imaginary = cos(angle) .* memory[:, 1] + sin(angle) .* memory[:, 0]
        keep = Unsqueeze(forget_t, axis=1)
        memory = keep .* Stack(real, imaginary, axis=1) + (1.0 - keep) .* c_t
        yield memory
    }
    states = LayerNorm(Rearrange(states, [N, T, P, D], [N, T, (P, D)]))
    y = Linear(states .* gate, out=D, use_bias=false)
    last = memory
}

layer HGRU2(x: [N, T, D], bound: [D], memory: [N, H, K, V]; eps: float)
    -> (y: [N, T, D], last: [N, H, K, V]) {
    """
    Recurrence of HGRN2 with an expanded state (HGRN2 Eq. 3), a matrix of `K × V` per head:
    `S_t = diag(f_t) S_t-1 + (1 - f_t)' i_t` and `y_t = o_t S_t`. This is gated linear attention
    with the output gate `o` as query, the input gate `1 - f` as key and the input as value.
    """
    o = SiLU(Linear(x, out=H * K, use_bias=false)) * K^-0.5
    forget = bound .+ (1.0 - bound) .* Sigmoid(Linear(x, out=H * K, use_bias=false))
    i = Linear(x, out=H * V, use_bias=false)
    o = Rearrange(o, [N, T, (H, K)], [N, T, H, K])
    forget = Rearrange(forget, [N, T, (H, K)], [N, T, H, K])
    i = Rearrange(i, [N, T, (H, V)], [N, T, H, V])
    heads = scan (o_t, forget_t, i_t) in (o, forget, i), axis=1 {
        keep = Unsqueeze(forget_t, axis=-1)
        memory = keep .* memory + (1.0 - keep) .* Unsqueeze(i_t, axis=-2)
        yield Sum(memory .* Unsqueeze(o_t, axis=-1), axes=-2)
    }
    heads = RMSNorm(Rearrange(heads, [N, T, H, V], [N, T, (H, V)]); eps)
    y = Linear(heads, out=D, use_bias=false)
    last = memory
}

layer Decoder(x: [N, T, D], states: [layers, S...]; layers: int, hidden: int, mixer: layer,
              norm: layer) -> (y: [N, T, D], next_states: [layers, S...]) {
    """
    `layers` blocks of a gated recurrence and a gated linear unit, each after a normalization, and
    the final norm. The lower bounds of the forget gates are cumulative sums of a softmax over the
    layers (HGRN §3.2): 0 in the first layer, larger in every next one and always below 1.
    """
    param lower_bounds: [layers, D]
    share = Softmax(lower_bounds, axis=0)
    bounds = CumSum(share, axis=0) .- share[0]
    lasts = for i in 0:layers {
        (a, last) = mixer(norm(x), bounds[i], states[i])
        x = x + a
        x = x + GatedMLP(norm(x); hidden)
        yield last
    }
    y = norm(x)
    next_states = Stack(lasts..., axis=0)
}

model HGRN(@dtype(:int64) ids: [N, T]; vocab: int = 50272, dim: int = 768, layers: int = 14,
           hidden: int = 1536) -> (logits: [N, T, vocab]) {
    """HGRN-150M. `logits[:, t]` scores the token after `ids[:, t]`."""
    param words: [vocab, dim]
    states = zeros([layers, N, 2, dim])
    (y, _) = Decoder(sqrt(dim) * Gather(words, ids), states; layers, hidden, mixer=HGRU,
                     norm=LayerNorm)
    logits = y * words'
}

model HGRN2(@dtype(:int64) ids: [N, T]; vocab: int = 32000, dim: int = 2048, layers: int = 24,
            expand: int = 128, hidden: int = 5632, eps: float = 1e-6)
    -> (logits: [N, T, vocab]) {
    """
    HGRN2 1.3B. `logits[:, t]` scores the token after `ids[:, t]`.

    Args:
        expand: width of a head, by which the state is larger than the model width.
    """
    param words: [vocab, dim]
    states = zeros([layers, N, dim ÷ expand, expand, expand])
    (y, _) = Decoder(Gather(words, ids), states; layers, hidden, mixer=HGRU2(; eps),
                     norm=RMSNorm(; eps))
    logits = Linear(y, out=vocab, use_bias=false)
}

model HGRN2Generate(@dtype(:int64) prompt: [N, P]; vocab: int = 32000, dim: int = 2048,
                    layers: int = 24, expand: int = 128, hidden: int = 5632, eps: float = 1e-6,
                    max_new: int = 128, eos: int = 2) -> (output: [N, P + max_new]) {
    """
    Continues every prompt with the most probable tokens until </s> or by `max_new` tokens. After
    the prompt every step reads only the last token: the states are all that is kept. The prompts
    of a batch have the same length.
    """
    param words: [vocab, dim]
    let decoder = Decoder(; layers, hidden, mixer=HGRU2(; eps), norm=RMSNorm(; eps))
    let head = Linear(; out=vocab, use_bias=false)
    states = zeros([layers, N, dim ÷ expand, expand, expand])
    (y, states) = decoder(Gather(words, prompt), states)
    token = ArgMax(head(y[:, P - 1]), axis=-1)
    tokens = Concat(prompt, Expand(arange(eos + 1, start=eos), [N, max_new]), axis=1)
    tokens = Where(arange(P + max_new) .== P, Unsqueeze(token, axis=1), tokens)
    ended = token .== eos
    step = arange(P + 2, start=P + 1)
    while !All(ended), max=max_new - 1 {
        (y, states) = decoder(Gather(words, Unsqueeze(token, axis=1)), states)
        token = Where(ended, eos, ArgMax(head(y[:, 0]), axis=-1))
        tokens = Where(arange(P + max_new) .== step, Unsqueeze(token, axis=1), tokens)
        ended = ended .| (token .== eos)
        step = step + 1
    }
    output = tokens
}
```

- **Fidelity:** faithful to the released HGRN-150M (`HGRN`) and HGRN2 1.3B (`HGRN2`), including the
  gates of the released code. `HGRN2Generate` generates with the recurrence; `HGRN` works the same
  way. Left out: the chunkwise algorithm, which computes the same function, the optional short
  convolutions of the FLA layer, which the released models do not use, and dropout.
- **Checked:** with the released weights the scores of HGRN-150M differ by at most 6.6e-5 from the
  released code and those of HGRN2 1.3B by at most 8.4e-5 from the parallel form of the FLA layer,
  for texts of 1 to 200 tokens, with the same most probable token everywhere. `HGRN2Generate` gives
  the same tokens as this form run on the whole text again for every token.
- **Recurrence:** std has the layer `GatedLinearAttention` for the recurrence of HGRN2; the block
  writes it out because generation has to start from a given state and return the last one.
- **Parameters:** 146,065,920 for HGRN-150M: token table 38,608,896, bounds 10,752, 14 blocks of
  7,674,624 and the last norm. 1,364,396,032 for HGRN2 1.3B: token table and output matrix
  65,536,000 each, bounds 49,152, 24 blocks of 51,386,368 and the last norm.
- **Std ops:** `SiLU`, `Linear`, `Rearrange`, `Sigmoid`, `cos`, `sin`, `Unsqueeze`, `Stack`,
  `LayerNorm`, `Sum`, `RMSNorm`, `Softmax`, `CumSum`, `GatedMLP`, `zeros`, `sqrt`, `Gather`,
  `ArgMax`, `Concat`, `Expand`, `arange`, `Where`, `All`.
- **Local layers:** `HGRU`, `HGRU2` and `Decoder`.
- **ONNX:** all three models export with `sinnd-onnx`: `HGRN` has 500 nodes and 14 `Scan` loops (879
  nodes with the loop bodies), `HGRN2` 814 with 24 loops (1,078) and `HGRN2Generate` 847 (2,153).
  The weights of HGRN2 1.3B exceed the 2 GiB of a protobuf file and need `--external-data`.

## References

- **Paper:** Zhen Qin, Songlin Yang, Yiran Zhong, "Hierarchically Gated Recurrent Neural Network for
  Sequence Modeling", NeurIPS 2023. <https://arxiv.org/abs/2311.04823>
- **Paper (HGRN2):** Zhen Qin, Songlin Yang, Weixuan Sun, Xuyang Shen, Dong Li, Weigao Sun, Yiran
  Zhong, "HGRN2: Gated Linear RNNs with State Expansion", COLM 2024.
  <https://arxiv.org/abs/2404.07904>
- **Code:** scripts <https://github.com/OpenNLPLab/HGRN> and <https://github.com/OpenNLPLab/HGRN2>,
  layer of HGRN <https://github.com/Doraemonzzz/hgru-pytorch>, layer of HGRN2 in Flash Linear
  Attention <https://github.com/fla-org/flash-linear-attention> (MIT)
- **Reference implementation:** released models <https://huggingface.co/OpenNLPLab/HGRN-150M> (with
  code, Apache-2.0) and <https://huggingface.co/fla-hub/hgrn2-1.3B-100B>
- **Further reading:** Songlin Yang et al., "Gated Linear Attention Transformers with
  Hardware-Efficient Training", ICML 2024. <https://arxiv.org/abs/2312.06635>; Yikang Shen et al.,
  "Ordered Neurons: Integrating Tree Structures into Recurrent Neural Networks", 2018 (ON-LSTM).
  <https://arxiv.org/abs/1810.09536>
