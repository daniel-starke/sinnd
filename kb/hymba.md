---
name: Hymba
aliases: [Hymba-1.5B, Hymba-125M, Hymba-350M]
authors: [Xin Dong, Yonggan Fu, Shizhe Diao, Wonmin Byeon, Zijia Chen, et al.]
organization: [NVIDIA, Georgia Institute of Technology, HKUST]
published: 2024-11-20
venue: ICLR 2025 (Spotlight)
field: sequence
fields: [language]
tags: [ssm, mamba, attention, hybrid, parallel-heads, meta-tokens, sliding-window-attention, kv-sharing, grouped-query-attention, rotary-embedding, swiglu, language-model, decoder, open-weights]
parameters:
  Hymba-125M: 125M
  Hymba-350M: 350M
  Hymba-1.5B-Base: 1.52B
  Hymba-1.5B-Instruct: 1.52B
license: NVIDIA Open Model License
sinnd: faithful
---

# Hymba

Hymba is a family of small language models from NVIDIA with attention heads and a Mamba head side by
side in every layer, learned tokens before every text, and a small cache for keys and values. With
1.5B parameters and 1.5T training tokens it beat all public models below 2B parameters of its time
on the average of seven tasks.

## Purpose and applications

Small language models for devices need the recall of attention without its cache, which grows with
the text. Earlier hybrids such as Samba, Zamba and [Jamba](jamba.md) stack Mamba layers and
attention layers. According to the authors this can create a bottleneck when a type of layer does
not suit the task at hand. Hymba lets both read the same input in every layer: the attention heads
recall details, the Mamba head summarizes the whole text.

The models with 125M, 350M and 1.5B parameters are meant for devices with little memory and for
applications that need short response times.

## Key innovations

- **Hybrid heads** (§2.1): one projection computes the queries, keys and values of the attention
  heads and the input and gate of a Mamba head. Their outputs are normalized, because those of the
  Mamba head are larger, averaged and passed through one output layer. At 300M parameters this is
  better than stacked layers by 1.1 points on reasoning and 4.7 points on recall.
- **Few global layers** (§2.2): only the first, the middle and the last layer attend to the whole
  text, the others to a window. With windows in all layers the recall drops by more than 20 points;
  the three global layers restore it, with 2.7 times the throughput and a quarter of the cache of
  global attention everywhere.
- **Shared keys and values** (§2.2): neighbouring layers use the same keys and values, which saves
  cache and parameters.
- **Meta tokens** (§2.3): 128 learned vectors before every text, which all tokens can attend to,
  also from the layers with a window. They take the attention that otherwise goes to the first token
  of the text, and improve the recall by 3.8 points. Their keys and values can be computed in
  advance.

## Architecture

Reference variant: Hymba-1.5B, 32 blocks of width 1,600.

| Stage | Operation | Output shape |
|---|---|---|
| Input | token ids of the Llama 2 tokenizer and a padding token, 32,001 | `[N, T]` |
| Embedding | learned 32,001 x 1,600 table, tied with the output layer; 128 learned tokens before the text | `[N, L, 1600]` with `L = T + 128` |
| 32 blocks | RMS norm; one projection to queries, keys, values, Mamba input and gate | `[N, 25, L, 64]`, `[N, 5, L, 64]`, `[N, 5, L, 128]`, `[N, L, 3200]` twice |
| | attention with rotary positions, 5 queries per key and value | `[N, L, 3200]` |
| | Mamba head: causal depthwise convolution over 4 tokens, SiLU, selective scan with 16 values per channel, gate | `[N, L, 3200]`, state `[N, 3200, 16]` |
| | mean of the two RMS-normalized outputs, linear 3,200 → 1,600, residual | `[N, L, 1600]` |
| | RMS norm, SwiGLU 1,600 → 5,504 → 1,600, residual | `[N, L, 1600]` |
| Output | RMS norm, without the learned tokens, product with the transposed token table | `[N, T, 32001]` |

The values are twice as wide as queries and keys, so that both kinds of heads give 3,200 channels.
The layers 0, 15 and 31 see all earlier tokens, the others the last 1,024 and the learned tokens.
The layers 1 and 2, 3 and 4, ..., 13 and 14, then 16 to 18, 19 and 20, ..., 29 and 30 share the keys
and values of the first layer of their group; the global layers have their own.

As in [Jamba](jamba.md), the step size, `B` and `C` of the Mamba head pass an RMS norm, which the
paper does not mention. The base of the rotary positions is raised from 10,000 to about 74,500 for
texts of 8,192 tokens (NTK scaling).

## Features

- **Small cache:** 79 MB for a text of 8K tokens in 16 bits, against 918 MB for Llama-3.2-3B and
  1,573 MB for SmolLM2-1.7B.
- **Context:** 8,192 tokens.
- **Checkpoints:** Hymba-1.5B-Base and Hymba-1.5B-Instruct on Hugging Face, in bfloat16. Weights of
  the models with 125M and 350M parameters are not in the authors' repository there.
- **Implementation:** the code comes with the weights and runs on NVIDIA GPUs only, since it needs
  the CUDA kernels of Mamba and FlexAttention; Hugging Face `transformers` has no version of its
  own. The repository has a minimal version of the layer.

## Compute and data

- **Training data:** DCLM-Baseline-1.0 for the first 1T tokens, then 500B tokens from SmolLM-Corpus
  and a proprietary data set (Figure 8); the appendix names 1T, 250B and 50B tokens of the three.
  The last 100B tokens are read in sequences of 8K tokens instead of 2K.
- **Training cost:** 128 A100 GPUs, time not reported; batches of 2M tokens, learning rate `3e-3`
  that falls to `1e-5` in the last fifth.
- **Results** (Table 2, average of MMLU, ARC-E, ARC-C, PIQA, WinoGrande, HellaSwag and SQuAD-C):
  Hymba-1.5B 61.06 with 1.5T tokens, SmolLM2-1.7B 60.04 with 11T, Llama-3.2-3B 59.74 with 9T,
  Qwen2.5-1.5B 59.51 with 18T. MMLU is 51.19, below the 60.92 of Qwen2.5. Trained on public data
  only it reaches 60.81.
- **Speed:** 664 tokens per second on an A100 with texts of 8K tokens and batches of 128, 2.79 times
  as fast as SmolLM2-1.7B and 3.49 times as Llama-3.2-3B.
- **Small models** (average of six tasks): 49.35 at 125M (SmolLM-135M 48.44) and 55.34 at 350M
  (SmolLM-360M 53.56).
- **Same training for all** (1B parameters, 100B tokens, Table 3): recall 49.50 and reasoning 54.57,
  against 47.33 and 52.82 for the Llama 3 architecture, 36.17 and 52.83 for Samba and 43.34 and
  52.52 for Mamba-2.
- **Instruction tuning:** Hymba-1.5B-Instruct averages 49.22 over MMLU, IFEval, GSM8K, GPQA and
  function calling, Qwen2.5-1.5B-Instruct 47.30.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Hymba-125M, Hymba-350M | 2024 | Smaller models of the same design | — |
| Hymba-1.5B-Instruct | 2024 | Fine-tuned on instructions, then with DPO | — |
| Samba | 2024 | Mamba layers and attention in a window by turns, each with a feed-forward network | — |
| Zamba | 2024 | Mamba layers and one attention layer whose weights are used in several places | — |
| Jamba | 2024 | One attention layer for seven Mamba layers, mixtures of experts | [Jamba](jamba.md) |

## Lineage

- **Predecessors:** [Mamba](mamba.md) (the Mamba head), [LLaMA](llama.md) (blocks, tokenizer, rotary
  positions), the stacked hybrids Samba, Zamba and [Jamba](jamba.md), [Longformer](longformer.md)
  (window with global tokens), cross-layer attention (shared keys and values) and attention sinks
  and registers (the learned tokens).
- **Successors:** [Titans](titans.md) names Hymba for its persistent tokens and compares its variant
  with a gate to a layer with different kinds of heads.

## Strengths and weaknesses

### Strengths

- Highest average of seven tasks among the public models below 2B parameters at its release, with a
  fraction of their training tokens.
- A small cache and high throughput on long texts.
- With the same data and size better than the architectures of Llama 3, Mamba-2 and Samba on most
  tasks, and better at finding a fact in texts longer than those of the training.

### Weaknesses

- The cache of the three global layers still grows with the text.
- The published code runs only on NVIDIA GPUs with special kernels.
- Weaker than Qwen2.5-1.5B on MMLU, more so without the proprietary data.
- Trained for 8K tokens and up to 1.5B parameters only.

## SiNND

```sinnd
import std.nn

layer MambaHead(u: [N, L, W], gate: [N, L, W]; states: int, rank: int, kernel: int, eps: float)
    -> (y: [N, L, W]) {
    """
    Mamba without its input and output projections: a causal depthwise convolution and SiLU, then
    the selective scan with `states` values per channel, a skip connection and the gate. Unlike in
    Mamba the step size, `B` and `C` are normalized before use.
    """
    param A_log: [W, states]
    param skip: [W]
    u = SiLU(Conv(u'; out=W, kernel, pad=(kernel - 1, 0), groups=W)')
    (rate, B, C) = Split(Linear(u, out=rank + 2states, use_bias=false), (rank, states, states),
                         axis=-1)
    delta = Softplus(Linear(RMSNorm(rate; eps), out=W))
    y = SelectiveScan(u, delta, -exp(A_log), RMSNorm(B; eps), RMSNorm(C; eps))
    y = (y + skip .* u) .* SiLU(gate)
}

layer HybridHeads(x: [N, L, D], cos_cache: [N, L, R], sin_cache: [N, L, R], mask: [L, L],
                  shared_k: [N, L, K] = nothing, shared_v: [N, L, V] = nothing;
                  heads: int, kv_heads: int, expand: int, states: int, rank: int, kernel: int,
                  eps: float)
    -> (y: [N, L, D], k: [N, L, kv_heads * (D ÷ heads)],
        v: [N, L, kv_heads * (expand * D ÷ heads)]) {
    """
    Attention heads and a Mamba head side by side (paper §2.1): one projection feeds both, and the
    mean of their normalized outputs goes through one output layer. `kv_heads` keys and values
    serve all `heads` queries. With `shared_k` and `shared_v`, the rotated keys and the values of an
    earlier layer, the layer has none of its own. Values are `expand` times as wide as keys.
    """
    let width = expand * D
    let k_size = kv_heads * (D ÷ heads)
    let v_size = kv_heads * (width ÷ heads)
    if isnothing(shared_k) {
        (q, k, v, u, gate) = Split(Linear(x, out=D + k_size + v_size + 2 * width, use_bias=false),
                                   (D, k_size, v_size, width, width), axis=-1)
        k = RotaryEmbedding(k, cos_cache, sin_cache; heads=kv_heads)
    } else {
        (q, u, gate) = Split(Linear(x, out=D + 2 * width, use_bias=false), (D, width, width),
                             axis=-1)
        k = shared_k
        v = shared_v
    }
    q = RotaryEmbedding(q, cos_cache, sin_cache; heads)
    a = ScaledDotProductAttention(q, k, v, mask; heads, kv_heads)
    m = MambaHead(u, gate; states, rank, kernel, eps)
    y = Linear((RMSNorm(a; eps) + RMSNorm(m; eps)) / 2, out=D, use_bias=false)
}

layer Decoder(x: [N, T, D]; layers: int, sharing: (int...), global: (int...), heads: int,
              kv_heads: int, expand: int, states: int, rank: int, kernel: int, hidden: int,
              window: int, meta: int, theta: float, eps: float) -> (y: [N, T, D]) {
    """
    Blocks of the hybrid heads and SwiGLU over the text with `meta` learned tokens before it. The
    layers `global` see all earlier tokens, the others the last `window` tokens and the learned
    ones; the layers `sharing` use the keys and values of the layer before them.
    """
    param tokens: [meta, D]
    h = Concat(Expand(Unsqueeze(tokens, axis=0), [N, meta, D]), x, axis=1)
    order = arange(meta + T)
    (cos_cache, sin_cache) = RotaryCache(Expand(order, [N, meta + T]); dim=D ÷ heads, theta)
    distance = Unsqueeze(order, axis=1) .- order
    causal = distance .>= 0
    full_mask = Where(causal, 0.0, -inf)
    local_mask = Where(causal .& ((distance .<= window) .| (order .< meta)), 0.0, -inf)
    k = zeros([N, meta + T, kv_heads * (D ÷ heads)])
    v = zeros([N, meta + T, kv_heads * (expand * D ÷ heads)])
    for i in 0:layers {
        let is_sharing = for a in sharing {
            yield ifelse(a == i, 1, 0)
        }
        let is_global = for a in global {
            yield ifelse(a == i, 1, 0)
        }
        mask = local_mask
        if sum(is_global) > 0 {
            mask = full_mask
        }
        u = RMSNorm(h; eps)
        if sum(is_sharing) > 0 {
            (u, _, _) = HybridHeads(u, cos_cache, sin_cache, mask, k, v; heads, kv_heads, expand,
                                    states, rank, kernel, eps)
        } else {
            (u, k, v) = HybridHeads(u, cos_cache, sin_cache, mask; heads, kv_heads, expand, states,
                                    rank, kernel, eps)
        }
        h = h + u
        h = h + GatedMLP(RMSNorm(h; eps); hidden)
    }
    y = RMSNorm(h; eps)[:, meta:end]
}

model Hymba(@dtype(:int64) ids: [N, T]; vocab: int = 32001, dim: int = 1600, layers: int = 32,
            sharing: (int...) = (2, 4, 6, 8, 10, 12, 14, 17, 18, 20, 22, 24, 26, 28, 30),
            global: (int...) = (0, 15, 31), heads: int = 25, kv_heads: int = 5, expand: int = 2,
            states: int = 16, rank: int = 100, kernel: int = 4, hidden: int = 5504,
            window: int = 1024, meta: int = 128, theta: float = 10000.0 * 7^(64.0 / 62),
            eps: float = 1e-6)
    -> (logits: [N, T, vocab]) {
    """
    Hymba-1.5B. `logits[:, t]` scores the token after `ids[:, t]`. The output layer is the token
    table.

    Args:
        sharing: the layers that use the keys and values of the layer before them.
        global: the layers whose attention is not limited to the window.
        meta: number of learned tokens before the text.
        theta: base of the rotary angles, raised from 10,000 for texts of 8,192 tokens (NTK).
    """
    param words: [vocab, dim]
    y = Decoder(Gather(words, ids); layers, sharing, global, heads, kv_heads, expand, states, rank,
                kernel, hidden, window, meta, theta, eps)
    logits = y * words'
}

model HymbaGenerate(@dtype(:int64) prompt: [N, P]; vocab: int = 32001, dim: int = 1600,
                    layers: int = 32,
                    sharing: (int...) = (2, 4, 6, 8, 10, 12, 14, 17, 18, 20, 22, 24, 26, 28, 30),
                    global: (int...) = (0, 15, 31), heads: int = 25, kv_heads: int = 5,
                    expand: int = 2, states: int = 16, rank: int = 100, kernel: int = 4,
                    hidden: int = 5504, window: int = 1024, meta: int = 128,
                    theta: float = 10000.0 * 7^(64.0 / 62), eps: float = 1e-6, max_new: int = 128,
                    eos: int = 2) -> (output: [N, P + max_new]) {
    """
    Continues every prompt with the most probable tokens until </s> or by `max_new` tokens. The
    prompts of a batch have the same length.
    """
    param words: [vocab, dim]
    let decoder = Decoder(; layers, sharing, global, heads, kv_heads, expand, states, rank, kernel,
                          hidden, window, meta, theta, eps)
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

- **Fidelity:** faithful to the released Hymba-1.5B-Base. Left out: padding, the caches for
  generation (the published configuration turns them off) and sampling.
- **Checked:** with the released weights the scores differ by at most 2.4e-5 (range -16 to 23) from
  a transcription of the official code, for texts of 20 and 80 tokens, with the same most probable
  token everywhere. `HymbaGenerate` gives the same tokens as the transcription run on the whole text
  again for every token. With random weights at two small sizes texts longer than the window and
  other groups of layers agree as well.
- **Parameters:** 1,522,797,824, as in the checkpoint: token table 51,201,600, learned tokens
  204,800, 17 blocks with keys and values of 46,700,932, 15 without of 45,164,932 and the last norm.
- **Attention:** the official code splits the values of 128 channels into two halves, because
  FlexAttention wants them as wide as the keys. Both use the same weights, so the result is that of
  one attention with wide values.
- **Std ops:** `SiLU`, `Conv`, `Split`, `Linear`, `Softplus`, `RMSNorm`, `SelectiveScan`, `exp`,
  `RotaryEmbedding`, `ScaledDotProductAttention`, `Concat`, `Expand`, `Unsqueeze`, `arange`,
  `RotaryCache`, `Where`, `zeros`, `GatedMLP`, `Gather`, `full`, `All`, `ArgMax`.
- **Local layers:** `MambaHead`, `HybridHeads` and `Decoder`.
- **ONNX:** both models export with `sinnd-onnx`: `Hymba` has 1,385 nodes with 32 `Scan` loops
  (1,769 with the loop bodies), `HymbaGenerate` 24 (1,809). The weights exceed the 2 GiB of a
  protobuf file and need `--external-data`.

## References

- **Paper:** Xin Dong, Yonggan Fu, Shizhe Diao, Wonmin Byeon, Zijia Chen, et al., "Hymba: A
  Hybrid-head Architecture for Small Language Models", ICLR 2025. <https://arxiv.org/abs/2411.13676>
- **Code:** <https://github.com/NVlabs/Hymba>
- **Reference implementation:** `modeling_hymba.py` with the released weights,
  <https://huggingface.co/nvidia/Hymba-1.5B-Base>
- **Further reading:** Liliang Ren et al., "Samba: Simple Hybrid State Space Models for Efficient
  Unlimited Context Language Modeling", 2024. <https://arxiv.org/abs/2406.07522>
