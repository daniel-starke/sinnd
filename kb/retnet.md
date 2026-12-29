---
name: RetNet
aliases: [Retentive Network, Retentive Networks]
authors: [Yutao Sun, Li Dong, Shaohan Huang, Shuming Ma, Yuqing Xia, et al.]
organization: [Microsoft Research, Tsinghua University]
published: 2023-07-17
field: sequence
fields: [language]
tags: [decoder, language-model, linear-attention, recurrence, exponential-decay, rotary, gated, linear-time, constant-memory, transformer-alternative]
parameters:
  RetNet 1.3B: 1.3B
  RetNet 1.3B (FLA): 1.35B
  RetNet 2.7B: 2.7B
  RetNet 6.7B: 6.7B
license: MIT
sinnd: faithful
---

# RetNet

RetNet (Retentive Network) replaces softmax attention with a multi-scale retention mechanism that
has three equivalent forms: a parallel form for training, a recurrent form that decodes in constant
memory and time, and a chunkwise recurrent form that trains long sequences with linear memory. It is
built to resolve the "impossible triangle" of Transformers, recurrent networks and linear-attention
models by combining training parallelism, low-cost inference and competitive language-model quality.

## Purpose and applications

A Transformer trains in parallel because every position computes its own output, but its key-value
cache grows with the context and makes decoding memory-bound. Recurrent networks decode with a
constant state but their steps are sequential, and earlier linear attention was weaker, according to
the paper because it struggles to encode position. RetNet derives a recurrence from a positionally
decayed inner product, keeps a matrix state per head and adds a swish gate and a per-head
normalization. The paper evaluates it as a foundation decoder for language models at 1.3B, 2.7B and
6.7B parameters, and reports lower training memory and higher throughput than the Transformer and
FlashAttention baselines while keeping validation perplexity comparable and scaling curves that
overtake the Transformer above 2B parameters.

The architecture is mainly of interest to decoder language models that need linear-time generation,
long-context training and a single block for both pre-filling and streaming. Its retention
recurrence is the fixed-decay member of the gated linear-attention family, and its matrix-state view
led to gated linear attention, gated DeltaNet, Kimi Delta Attention and the gated retention of YOCO.

## Key innovations

- **Retention with a matrix state:** each head keeps a state `S` of shape `K × V` and updates it as
  `S_n = γ S_{n-1} + K_n^T V_n`, reading `O_n = Q_n S_n` (Eq. 6). Reading the unrolled sum as
  `Q K^T ⊙ D` with a causal exponential decay mask `D_nm = γ^(n-m)` gives the parallel form for
  training (Eq. 5), and grouping tokens into chunks gives the chunkwise recurrent form (Eq. 7).
- **Multi-scale decay:** every head `h` gets a different fixed decay `γ_h` (Eq. 8). Heads with large
  `γ` retain a long history while fast heads follow local changes, so the layer sees a range of time
  scales without learned forget gates.
- **xPos relative rotation:** queries and keys are rotated by position-dependent angles `e^{i n θ}`
  and `e^{-i m θ}`, the relative position scheme of xPos (Eq. 3-5), so the retention score depends
  on content and relative distance. In code this is a rotary embedding of queries and keys.
- **Gated multi-scale retention:** a swish gate `WG` and an output projection `WO` surround the head
  outputs, and a per-head normalization (GroupNorm in the paper, RMS norm in the later code)
  balances the different variances of the decay scales (Eq. 8, Sub-LayerNorm).
- **Three equivalent forms:** the same layer trains in parallel, decodes one token at a time with a
  constant state, or reads chunks of 512 tokens, parallel inside a chunk and recurrent between
  chunks, with memory linear in the length (Eq. 5-7, Table 1).

## Architecture

Reference variant: the released 1.3B model of the project Flash Linear Attention (FLA), the RetNet
baseline of the GLA paper; the authors of RetNet released code but no weights. It has 24 blocks of
width 2,048 with 8 heads of 256 channels for queries and keys and 512 for values.

| Stage | Operation | Output shape |
|---|---|---|
| Input | token ids of the Mistral tokenizer, 32,000 tokens | `[N, T]` |
| Embedding | learned 32,000 x 2,048 table, not shared with the output | `[N, T, 2048]` |
| 24 blocks | RMS norm; queries and keys 2,048 → 2,048 each, values and gate 2,048 → 4,096 each | `[N, 8, T, 256]` twice, `[N, 8, T, 512]`, `[N, T, 4096]` |
| | rotate queries and keys by position; retention with the decay `1 - 2^(-5 - h)` in head `h` | `[N, 8, T, 512]`, state `[N, 8, 256, 512]` |
| | RMS norm per head, multiply by `SiLU(gate)`, linear 4,096 → 2,048, residual | `[N, T, 2048]` |
| | RMS norm; SwiGLU 2,048 → 2,816 → 2,048, residual | `[N, T, 2048]` |
| Output | RMS norm, linear 2,048 → 32,000 | `[N, T, 32000]` |

For one head, `Retention(X) = (Q Kᵀ ⊙ D) V` with `D[n, m] = γ^(n - m)` for `n ≥ m` and 0 above the
diagonal. The same output follows from a state of `256 x 512` numbers: `S_n = γ S_n-1 + K_nᵀ V_n`
and `Y_n = Q_n S_n`. Keys are divided by `√256`. The official code also divides every row of scores
by positive numbers to stay in the range of 16-bit floats; the norm after the retention removes such
factors.

**Versions.** The paper describes a feed-forward network of two matrices with GELU, layer norms and
a group norm per head. Since October 2023 the official code (TorchScale) uses RMS norms and a gated
network with three matrices, and to keep the size its values and feed-forward network are narrower
(3,456 instead of 4,096 channels at width 2,048). TorchScale and FLA differ in three details, which
the block selects with `torchscale`: the lowest rotation frequency (exactly 1 / 10,000, or one step
above it as in RoPE), which channels form a pair (neighbours, or the two halves of the head), and
the norm per head (without a learned scale, or with one scale for all heads). The paper's language
models use the decays `γ = 1 - exp(linspace(log 1/32, log 1/512, h))` instead of the default.

## Features

- **Three execution forms:** parallel for training, recurrent for decoding, and chunkwise recurrent
  with chunks of 512 tokens for long sequences. The parallel form costs O(T²) like attention; the
  chunkwise form uses O(T) memory and `O(T D (B + K))` operations for chunks of `B` tokens and heads
  of `K` channels.
- **Constant-state decoding:** the recurrent form keeps only `heads × head_dim × head_value` state
  values per layer, no key-value cache; for 1.3B this is 1,048,576 floats (4 MiB in 32 bits) per
  layer and 96 MiB for 24 layers. In the paper the 6.7B model needs about 3% more memory than its
  weights, and its throughput does not depend on the length. It decodes texts of 8k tokens 8.4 times
  faster than a Transformer with 70% less memory.
- **Positions without a position table:** relative position comes from xPos rotation and exponential
  decay; there are no absolute position embeddings. The models are trained on 2,048 tokens; the
  training cost is measured with 8,192.
- **Sizes and language-model setup:** 1.3B (2,048 wide, 24 layers, 8 heads, FFN 4,096), 2.7B (2,560
  wide, 32 layers, 10 heads, FFN 5,120) and 6.7B (4,096 wide, 32 layers, 16 heads, FFN 8,192), plus
  a 13B row in the training-cost table. Head dimension is 256 for queries and keys and 512 for
  values at every size.
- **Implementation:** the official code is PyTorch in TorchScale (`RetNetDecoder`) without special
  kernels, which the paper names as future work; FLA has fused Triton kernels.
- **Checkpoints:** the authors published no weights. FLA has `fla-hub/retnet-1.3B-100B`
  (1,351,727,104 parameters) and `fla-hub/retnet-2.7B-100B` (2,722,548,224), base models trained on
  100B tokens, MIT.

## Compute and data

- **Training data:** a curated compilation of The Pile, C4 and The Stack, 100B tokens, with a
  `<bos>` token before each sequence; batches of 4M tokens, sequences of up to 2,048 tokens, 25,000
  steps (Tables 2 and 7). The FLA models are trained on 100B tokens of SlimPajama.
- **Training cost:** 512 AMD MI200 GPUs, time not reported; AdamW with `β1 = 0.9`, `β2 = 0.98`,
  weight decay 0.05 in the text and 0.01 in Table 7, linear decay of the learning rate after 375
  warmup steps, dropout 0.1 and gradient clipping 2.0; parameters initialized with the DeepNet
  scheme. On eight A100-80GB GPUs at 8,192 tokens (Table 4), RetNet needs 34.5 GB and trains on
  73,344.8 words/s at 1.3B (Transformer 74.8 GB / 10,832.4 wps; with FlashAttention 38.8 GB /
  63,965.2 wps), 42.0 GB / 38,921.2 wps at 2.7B (69.6 GB / 5,186.0; 42.1 GB / 34,990.2), 48.0 GB /
  17,458.6 wps at 6.7B (69.0 GB / 2,754.4; 51.4 GB / 16,230.1) and 45.9 GB / 8,642.2 wps at 13B
  (61.4 GB / 1,208.9; 46.3 GB / 7,945.1).
- **Results:** validation perplexity is comparable to the Transformer at 1.3B-6.7B and RetNet starts
  to outperform the Transformer above 2B parameters (Figure 5). With a context of 2,048 tokens the
  perplexity is 11.98 for RetNet against 12.35 for the Transformer, 12.14 against 12.56 with 1,024
  tokens and 13.09 against 13.55 with 512 (Table 8). At 6.7B, zero-shot average on HellaSwag, BoolQ,
  COPA, PIQA, Winograd, Winogrande and StoryCloze is 69.51 against 66.07, and 4-shot average 69.76
  against 66.44 (Table 3). In the 200M-parameter comparison, in-domain perplexity is 26.05 for
  RetNet against 30.92 for RWKV, 29.97 for H3, 32.08 for Hyena and 40.24 for Linear Transformer
  (Table 5). Removing the swish gate (27.84), the head normalization (27.54), the decay (27.86),
  multi-scale decay (27.02) or using 64-channel heads (27.68) all worsen the 26.05 (Table 6). In the
  comparison of the GLA paper, trained on SlimPajama, the 1.3B RetNet reaches a perplexity of 18.64
  on WikiText against 16.85 for the Transformer, 17.06 for Mamba and 17.22 for GLA.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| RetNet 2.7B / 6.7B | 2023 | Same block with widths 2,560 / 4,096, 32 layers, 10 / 16 heads and feed-forward networks of 5,120 / 8,192 | — |
| TorchScale 1.3B | 2023 | Size `retnet_xl` of the official code: values and SwiGLU of 3,456 channels | — |
| Gated RetNet (RetNet-3) | 2024 | The decay depends on the token; used in the first half of YOCO, a decoder whose second half attends to one shared key-value cache | — |
| Gated linear attention | 2023 | One decay per key channel, which depends on the token | [Gated Linear Attention](gated-linear-attention.md) |
| Gated DeltaNet | 2024 | A decay per head that depends on the token, and the delta rule, which replaces the value stored for a key | [Gated DeltaNet](gated-deltanet.md) |
| Kimi Delta Attention | 2025 | Delta rule with one decay per key channel | [Kimi Linear](kimi-linear.md) |
| Lightning attention | 2025 | Fixed decays per head, slower in deeper layers, in the hybrid decoder MiniMax-01 | [MiniMax-01](minimax-01.md) |

## Lineage

- **Predecessors:** [Transformer](transformer.md) (the block and the attention it replaces),
  [Linear Transformer](linear-transformer.md) (the `QK^T V` linear-attention view),
  [Attention Free Transformer](attention-free-transformer.md) and [RWKV](rwkv.md) (recurrences with
  an exponential decay), [S4](s4.md) (the recurrence with fixed `Q` and `K`), xPos (Sun et al. 2022,
  rotation by position) and Sub-LayerNorm (Wang et al. 2022, the norm inside the layer).
- **Successors:** [Gated Linear Attention](gated-linear-attention.md) (input-dependent per-channel
  decay), [Gated DeltaNet](gated-deltanet.md) with the hybrids [Qwen3-Next](qwen3-next.md) and
  [Kimi Linear](kimi-linear.md), and Gated RetNet, the recurrent half of YOCO. Mamba-2
  ([Mamba](mamba.md)) has the same recurrence with a decay per head that depends on the token.

## Strengths and weaknesses

### Strengths

- One layer gives parallel training, decoding with constant memory and time per token, and training
  with linear memory on long sequences; the three forms compute the same function.
- On the paper's language-modeling setup it matches the Transformer at 1.3B-6.7B, overtakes it above
  2B parameters, and leads on the 6.7B zero-shot and few-shot comparisons (69.51 against 66.07
  zero-shot average) while training needs less memory and runs faster than both the Transformer and
  its FlashAttention version (Table 4).
- The state is a matrix per head, which holds more than the vector state of RWKV-4, and the decay is
  a fixed number per head that costs nothing to compute.
- All forms are a few matrix products, so the layer is fast without special kernels.

### Weaknesses

- The state is `heads × head_dim × head_value` values per layer (for 1.3B, 4 MiB in 32 bits per
  layer and 96 MiB for all), much larger than the states of RWKV-4 or Mamba.
- The decay `γ_h` is fixed per head and independent of the input, so the layer cannot learn to
  forget or reset content like a gated linear attention, gated DeltaNet or selective state-space
  model; in the GLA paper it is behind GLA in all eight language and reasoning tests at 1.3B.
- The parallel form costs quadratic time and memory like attention; long texts need the chunkwise
  form.
- No official weights were released, and paper, official code and the released third-party models
  differ in norms, feed-forward network, widths and rotation.
- The paper reports no benchmark for long contexts or retrieval; its quality results stop at 2,048
  tokens. In the GLA paper RetNet finds far fewer facts in a text than a Transformer (FDA 14.3%
  against 27.4%, SWDE 42.8% against 66.6%).

## SiNND

```sinnd
import std.nn

layer RetentionAngles(@dtype(:float32) positions: [N, T]; dim: int, torchscale: bool)
    -> (cos_cache: [N, T, R], sin_cache: [N, T, R]) {
    """
    Angles of the position rotation (paper Eq. 5), `positions` times one frequency per channel
    pair, from 1 down to about 1 / 10,000. The official code reaches 1 / 10,000 exactly in the last
    pair, the released model stops one step earlier, as RoPE does.
    """
    let R = dim / 2
    let frequencies = for i in 0:R {
        yield 10000.0^(-1.0 * i / ifelse(torchscale, R - 1, R))
    }
    angles = Unsqueeze(positions, axis=-1) .* const(frequencies)
    cos_cache = cos(angles)
    sin_cache = sin(angles)
}

layer Retention(q: [N, H, T, K], k: [N, H, T, K], v: [N, H, T, V], memory: [N, H, K, V])
    -> (y: [N, H, T, V], last: [N, H, K, V]) {
    """
    Retention in its chunkwise recurrent form (paper Eq. 7). Inside the chunk of `T` tokens the
    score `q·k` of two tokens fades with their distance; all tokens before the chunk are summed up
    in `memory`. From a zero memory this is the parallel form (Eq. 5), with one token per chunk the
    recurrent form (Eq. 6). Head `h` keeps `1 - 2^(-5 - h)` of its state per token.
    """
    let rates = for h in 0:H {
        yield log(1.0 - 2.0^(-5.0 - h))
    }
    rate = Reshape(const(rates), [1, H, 1, 1])
    row = Unsqueeze(arange(T, step=1.0), axis=-1)
    distance = row - row'
    decay = Where(distance .>= 0.0, exp(rate .* distance), 0.0)
    y = (q * k' .* decay) * v + exp(rate .* (row + 1.0)) .* (q * memory)
    last = k' * (exp(rate .* (T - 1.0 - row)) .* v) + exp(T * rate) .* memory
}

layer MultiScaleRetention(x: [N, T, D], cos_cache: [N, T, R], sin_cache: [N, T, R],
                          memory: [N, H, K, V]; torchscale: bool, eps: float)
    -> (y: [N, T, D], last: [N, H, K, V]) {
    """
    Gated multi-scale retention (paper Eq. 8): `H` heads with their own decay, each normalized on
    its own, multiplied by a swish gate. Values are wider than queries and keys.
    """
    q = Linear(x, out=H * K, use_bias=false)
    k = Linear(x, out=H * K, use_bias=false) * K^-0.5
    v = Linear(x, out=H * V, use_bias=false)
    gate = SiLU(Linear(x, out=H * V, use_bias=false))
    q = RotaryEmbedding(q, cos_cache, sin_cache; heads=H, interleaved=torchscale)
    k = RotaryEmbedding(k, cos_cache, sin_cache; heads=H, interleaved=torchscale)
    q = Rearrange(q, [N, T, (H, K)], [N, H, T, K])
    k = Rearrange(k, [N, T, (H, K)], [N, H, T, K])
    v = Rearrange(v, [N, T, (H, V)], [N, H, T, V])
    (heads, last) = Retention(q, k, v, memory)
    if torchscale {
        heads = heads ./ sqrt(Mean(heads .* heads, axes=-1, keepdims=true) + eps)
    } else {
        heads = RMSNorm(heads; eps)
    }
    y = Linear(gate .* Rearrange(heads, [N, H, T, V], [N, T, (H, V)]), out=D, use_bias=false)
}

layer Decoder(x: [N, T, D], states: [layers, N, H, K, V], @dtype(:float32) start: [1];
              layers: int, hidden: int, act: layer, torchscale: bool, eps: float)
    -> (y: [N, T, D], next_states: [layers, N, H, K, V]) {
    """
    `layers` blocks of retention and a gated feed-forward network (paper Eq. 9), each after a
    normalization, and the final norm. `start` is the position of the first token.
    """
    positions = Expand(start + arange(T, step=1.0), [N, T])
    (cos_cache, sin_cache) = RetentionAngles(positions; dim=K, torchscale)
    lasts = for i in 0:layers {
        (a, last) = MultiScaleRetention(RMSNorm(x; eps), cos_cache, sin_cache, states[i];
                                        torchscale, eps)
        x = x + a
        x = x + GatedMLP(RMSNorm(x; eps); hidden, act)
        yield last
    }
    y = RMSNorm(x; eps)
    next_states = Stack(lasts..., axis=0)
}

model RetNet(@dtype(:int64) ids: [N, T]; vocab: int = 32000, dim: int = 2048, layers: int = 24,
             heads: int = 8, values: int = 4096, hidden: int = 2816, act: layer = SiLU,
             torchscale: bool = false, eps: float = 1e-6) -> (logits: [N, T, vocab]) {
    """
    RetNet 1.3B in the parallel form. `logits[:, t]` scores the token after `ids[:, t]`.

    Args:
        values: width of the values of all heads together.
        torchscale: details of the official code (angles, order of the rotated channels, head
            norm without a scale) instead of those of the released model.
    """
    param words: [vocab, dim]
    states = zeros([layers, N, heads, dim ÷ heads, values ÷ heads])
    (y, _) = Decoder(Gather(words, ids), states, zeros([1]); layers, hidden, act, torchscale, eps)
    logits = Linear(y, out=vocab, use_bias=false)
}

model RetNetGenerate(@dtype(:int64) prompt: [N, P]; vocab: int = 32000, dim: int = 2048,
                     layers: int = 24, heads: int = 8, values: int = 4096, hidden: int = 2816,
                     act: layer = SiLU, torchscale: bool = false, eps: float = 1e-6,
                     max_new: int = 128, eos: int = 2) -> (output: [N, P + max_new]) {
    """
    Continues every prompt with the most probable tokens until </s> or by `max_new` tokens. The
    prompt is read in the parallel form, every later token in the recurrent form, which needs only
    the states. The prompts of a batch have the same length.
    """
    param words: [vocab, dim]
    let decoder = Decoder(; layers, hidden, act, torchscale, eps)
    let head = Linear(; out=vocab, use_bias=false)
    states = zeros([layers, N, heads, dim ÷ heads, values ÷ heads])
    (y, states) = decoder(Gather(words, prompt), states, zeros([1]))
    token = ArgMax(head(y[:, P - 1]), axis=-1)
    tokens = Concat(prompt, Expand(arange(eos + 1, start=eos), [N, max_new]), axis=1)
    tokens = Where(arange(P + max_new) .== P, Unsqueeze(token, axis=1), tokens)
    ended = token .== eos
    step = arange(P + 1.0, start=P, step=1.0)
    while !All(ended), max=max_new - 1 {
        (y, states) = decoder(Gather(words, Unsqueeze(token, axis=1)), states, step)
        token = Where(ended, eos, ArgMax(head(y[:, 0]), axis=-1))
        step = step + 1.0
        tokens = Where(arange(P + max_new, step=1.0) .== step, Unsqueeze(token, axis=1), tokens)
        ended = ended .| (token .== eos)
    }
    output = tokens
}
```

- **Fidelity:** faithful to the released 1.3B model of FLA; `torchscale=true` computes the official
  layer, for example as `retnet_xl` with `values=3456`, `hidden=3456` and `act=SiLU`. Left out: the
  division of the scores for 16-bit floats, which the norm after the retention removes, dropout and
  the split of a long text into several chunks (the block reads the prompt as one chunk).
- **Checked:** with the released weights the scores differ by at most 2.7e-5 (range -23 to 22) from
  the parallel form of the reference code, for texts of 1 to 200 tokens, with the same most probable
  token everywhere. `RetNetGenerate` gives the same tokens as the parallel form run on the whole
  text again for every token. The official layer (`torchscale=true`, GELU) agrees with TorchScale's
  parallel form to 2.9e-5 at a small size with random weights.
- **Parameters:** 1,351,727,104: token table and output matrix 65,536,000 each, 24 blocks of
  50,860,544 and the last norm. The paper's sizes with two feed-forward matrices of 4,096 channels
  have 50,335,744 per block, 1.21B without the token tables; the size of the vocabulary is not
  given.
- **Std ops:** `Unsqueeze`, `const`, `cos`, `sin`, `Reshape`, `arange`, `Where`, `exp`,
  `Linear`, `SiLU`, `RotaryEmbedding`, `Rearrange`, `sqrt`, `Mean`, `RMSNorm`, `Expand`, `GatedMLP`,
  `Stack`, `zeros`, `Gather`, `ArgMax`, `Concat`, `All`.
- **Local layers:** `RetentionAngles` (std `RotaryCache` has the angles of RoPE only), `Retention`,
  `MultiScaleRetention` and `Decoder`.
- **ONNX:** both models export with `sinnd-onnx`: `RetNet` has 1,669 nodes without a loop,
  `RetNetGenerate` 1,700 (3,253 with the loop body). The weights exceed the 2 GiB of a protobuf file
  and need `--external-data`.

## References

- **Paper:** Yutao Sun, Li Dong, Shaohan Huang, Shuming Ma, Yuqing Xia, Jilong Xue, Jianyong Wang,
  Furu Wei, "Retentive Network: A Successor to Transformer for Large Language Models", 2023.
  <https://arxiv.org/abs/2307.08621>
- **Code:** TorchScale <https://github.com/microsoft/torchscale> (MIT), project page
  <https://github.com/microsoft/unilm/tree/master/retnet>
- **Reference implementation:** Flash Linear Attention
  <https://github.com/fla-org/flash-linear-attention> (`MultiScaleRetention`), released weights
  <https://huggingface.co/fla-hub/retnet-1.3B-100B>
- **Further reading:** Yutao Sun et al., "A Length-Extrapolatable Transformer", 2022 (xPos).
  <https://arxiv.org/abs/2212.10554>; Songlin Yang et al., "Gated Linear Attention Transformers with
  Hardware-Efficient Training", 2023. <https://arxiv.org/abs/2312.06635>; Yutao Sun et al., "You
  Only Cache Once: Decoder-Decoder Architectures for Language Models", 2024 (Gated RetNet).
  <https://arxiv.org/abs/2405.05254>
