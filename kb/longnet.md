---
name: LongNet

authors: [Jiayu Ding, Shuming Ma, Li Dong, Xingxing Zhang, Shaohan Huang, et al.]
organization: [Microsoft Research, Xi'an Jiaotong University]
published: 2023-07-05
field: language
fields: [sequence]
tags: [transformer, decoder-only, sparse-attention, dilated-attention, long-context, linear-complexity, relative-position, language-model, autoregressive]
parameters:
  LongNet base (cl100k, untied head): 239M
  LongNet 125M: 125M
  LongNet 350M: 350M
  LongNet 760M: 760M
  LongNet 2.7B: 2.7B
license: MIT
sinnd: faithful
---

# LongNet

LongNet replaces the quadratic self-attention of a Transformer decoder with *dilated attention*: the
sequence is cut into segments, every head keeps one phase of a dilated grid inside each segment, and
several segment lengths and dilation rates are mixed, so the cost grows linearly in the length
(`O(N d)`) and any two tokens connect in `O(log N)` steps. The paper trains language models on
source code with better perplexity than sparse Transformers for texts of up to 32K tokens, and shows
with a distributed algorithm that the runtime stays nearly constant up to 1 billion tokens.

## Purpose and applications

Long-context language modeling needs a Transformer whose attention cost grows linearly with the
length without losing access to far-away tokens. Sliding windows keep the cost linear but forget the
start of the sequence; fixed sparse patterns such as Sparse Transformer keep a global path at
`O(N √N)` cost; linear-attention and state-space models are cheaper but often weaker at standard
lengths. LongNet keeps exact softmax attention over a subset of keys chosen by a multi-scale dilated
grid, a fixed sparse pattern whose receptive field grows exponentially with the number of patterns.
Its attention is a drop-in replacement for standard multi-head attention: gathering Q, K and V into
segments and scattering the outputs back makes each pattern a dense attention call that can reuse
FlashAttention, kernel fusion and quantization.

The target application is long-context language modeling, tested on source code. The paper also
describes how the text can be divided among devices.

## Key innovations

- **Dilated attention** (Section 2.2, Eq. 3-8): split `Q, K, V` into segments of length `w` and in
  each segment keep every `r`-th position, `i w, i w + r, i w + 2 r, ...`. The selected `w / r`
  positions attend to each other, and the outputs are scattered back with zeros elsewhere. The FLOPs
  of one pattern are `2 N w d / r²` (Eq. 16), and the computation is a dense attention after gather
  and scatter, so existing attention kernels apply unchanged.
- **Mixture of dilation scales** (Section 2.2, Eq. 9-12): several patterns `{w_i, r_i}` run in
  parallel with geometric segment lengths and dilation rates, `w_0 < w_1 < ... < N` and
  `1 = r_0 < r_1 < ...`. Their outputs are mixed with weights `α_i = s_i / Σ_j s_j`, where `s_i` is
  the denominator of the softmax of pattern `i`; this is equivalent to gathering the keys of all
  patterns into one softmax and concentrates exact attention on short distances while making global
  attention cheaper. The total cost is `2 N d Σ_i w_i / r_i²`, which is `O(N d)` for a geometric
  schedule (Eq. 17-18).
- **Exponential attentive field and logarithmic dependency** (Section 2.4, Eq. 19-20): with a common
  ratio `α > 1`, a token reaches a distance that grows geometrically with the number of hops and the
  path length between any two tokens is `O(log N)`.
- **Multi-head dilation offsets** (Section 2.3, Eq. 13-15): head `j` uses the phase `s_j = j mod r`
  of the dilated grid (the release instead gives blocks of `H / r` neighbouring heads the same
  phase), so the heads of one pattern cover all `r` phases of the segment.
- **Sequence-parallel distributed trainer** (Section 3.1, Eq. 21-25): split the sequence across
  devices, project each shard locally, and all-gather only the sparsified keys and values of
  patterns longer than the local shard. Their sizes are independent of the sequence length, so
  communication stays constant as the sequence is scaled to 1 billion tokens (Figure 5).

## Architecture

Reference variant: the model of Section 4.1 and Table 3 — a MAGNETO decoder with 12 blocks of width
768, 12 attention heads, a 3,072-wide GELU feed-forward network and XPOS positions, for texts of up
to 32,768 tokens of tiktoken `cl100k_base`. Attention uses the five patterns of Section 4.2: segment
lengths `(2048, 4096, 8192, 16384, 32768)` and dilation ratios `(1, 2, 4, 6, 12)`.

| Stage | Operation | Output shape |
|---|---|---|
| Input | token ids | `[N, T]` |
| Embedding | 100,256-entry token table, no absolute positions | `[N, T, 768]` |
| 12 blocks | pre-norm; XPOS on Q and K; 12-head dilated attention over 5 segment/dilation patterns, mixed by log-sum-exp; Sub-LN before the output projection; residual; pre-norm GELU network 768 -> 3072 -> 768 with Sub-LN on the hidden layer; residual | `[N, T, 768]` |
| Final norm | LayerNorm | `[N, T, 768]` |
| Output | untied projection to the 100,256 `cl100k_base` token logits | `[N, T, 100256]` |

Inside one pattern of segment length `w` and dilation rate `r`, a segment of `w` positions becomes
`l = ceil(w / r)` sparse positions per head; heads in one phase group use the same positions and
unused positions at the end of a segment are padding. Scoring is ordinary causal dot-product
attention with scale `1 / √d_head`, and the denominators of the softmax weight the patterns in the
mixture. XPOS applies standard interleaved rotary angles to positions `0 .. T - 1`, with a per-pair
scale `((2j + 0.4 d) / (1.4 d))^(p / scale_base)` for queries and its reciprocal for keys, where `p`
is the position centered on the sequence and `scale_base = 512`.

## Features

- **Long-context attention:** `O(N d)` FLOPs for a geometric dilation schedule instead of `O(N² d)`,
  `O(log N)` token path length, and no learned position table (XPOS).
- **Drop-in and kernel-friendly:** gather and scatter turn each dilated pattern into dense attention
  over segments, so FlashAttention, quantization and fused kernels work without custom sparse
  kernels; the release uses FlashAttention.
- **Distributed sequence parallelism:** the sparse keys and values gathered across devices have
  constant size, which the paper uses to run attention up to 1 billion tokens with nearly constant
  runtime (Figure 5).
- **Longer texts than in training:** the paper reads them with XPOS and blockwise causal attention,
  which works for moderate factors but not for texts much longer than those of the training.
- **Experiments with 2K to 32K tokens:** the result for 1B tokens is a measurement of the runtime,
  not a trained model.
- **No released weights:** only the code is public, in `microsoft/torchscale` (MIT).

## Compute and data

- **Training data:** The Stack, source code in over 300 programming languages, tokenized with
  tiktoken `cl100k_base`.
- **Training setup (Table 3):** 12 layers, width 768, feed-forward 3,072, 12 heads, learning rate
  `6e-4` with polynomial decay, 750 warm-up steps, Adam `β = (0.9, 0.98)`, gradient clipping 2.0,
  dropout 0.0, weight decay 0.01, 0.5M tokens per batch for 300K steps. The scale series of Table 4
  uses 125M (12/768/12), 350M (24/1024/16), 760M (24/1536/16) and 2.7B (32/2560/32) models; the 2.7B
  model is trained on 300B tokens and the smaller models on about 40B tokens (Section 4.4).
- **Results (Table 2):** GitHub perplexity of the 32K-trained LongNet at test lengths 2K / 8K / 32K
  is 4.37 / 3.33 / 3.01, against 5.15 / 4.00 / 3.64 for the 32K Sparse Transformer and 4.24 / 5.07 /
  11.29 for the dense 2K Transformer. The 8K LongNet row is 4.23 / 3.24 / 3.36 and the 16K row 4.27
  / 3.26 / 3.31.
- **Scaling:** test loss follows a power law with compute across 125M to 2.7B parameters (Figure
  7a), and the test loss falls steadily with a longer context (Figure 7b).

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| LongNet 125M / 350M / 760M / 2.7B | 2023 | scaling series of Table 4: 12/768/12, 24/1024/16, 24/1536/16, 32/2560/32 layers/width/heads; 2.7B trained on 300B tokens | — |
| LongNet encoder | 2023 | the same attention without the causal mask, in the released code | — |
| LongViT | 2023 | LongNet encoder for microscope images of up to 32,768 x 32,768 pixels, cut into millions of patches | — |
| Sparse Transformer | 2019 | fixed factorized local plus strided or block-summary pattern, `O(N √N)` cost | [Sparse Transformer](sparse-transformer.md) |
| Longformer | 2020 | sliding window plus a few global tokens, linear in the length for the window | [Longformer](longformer.md) |
| Reformer | 2020 | locality-sensitive hashing instead of a fixed grid, reversible layers | [Reformer](reformer.md) |
| Linear Transformer / Performer | 2020 | kernel feature maps make attention linear with a constant-size state | [Linear Transformer](linear-transformer.md) |

## Lineage

- **Predecessors:** the [Transformer](transformer.md) decoder; fixed sparse attention of
  [Sparse Transformer](sparse-transformer.md) and [Longformer](longformer.md); the linear-attention
  line of [Linear Transformer](linear-transformer.md) and [Reformer](reformer.md); the MAGNETO
  (Foundation Transformers) decoder and its Sub-LN; XPOS from the Length-Extrapolatable Transformer;
  FlashAttention for the dense attention kernels under the gather/scatter.
- **Successors:** LongViT applies the encoder to very large images.

## Strengths and weaknesses

### Strengths

- Linear `O(N d)` attention cost with a logarithmic token dependency, using ordinary dense attention
  after gather and scatter instead of custom sparse kernels.
- Better perplexity than a Sparse Transformer of the same compute at every length (for example 3.01
  against 3.64 at 32K), and a loss that follows a power law up to 2.7B parameters, as for dense
  Transformers.
- The sequence-parallel trainer communicates only constant-size sparse key/value shards, which makes
  the 1-billion-token length feasible across devices.

### Weaknesses

- The segment lengths and dilation ratios are fixed by hand and geometric; the approximation gives
  every query only a subset of keys in each pattern, so exact long-range comparisons rely on the
  mixture and multiple layers.
- The paper's experiments only train language models up to 32K tokens; the 1B-token claim is a
  runtime and distributed-feasibility result, not a trained 1B-token model.
- The published implementation needs FlashAttention, and there are no official weights.
- Generation still needs the keys and values of all earlier positions.

## SiNND

```sinnd
import std.nn

layer XPos(x: [N, T, H, C]; scale_base: float, inverse: bool) -> (y: [N, T, H, C]) {
    """
    Rotary positions whose channel pairs also grow with the place, each pair at its own rate, and
    shrink for the keys (`inverse`), so that a score falls with the distance.
    """
    (c, s) = RotaryCache(Unsqueeze(arange(T, step=1.0), axis=0), dim=C)
    rate = (arange(C / 2, step=1.0) * 2.0 + 0.4C) / 1.4C
    power = (arange(T, step=1.0) - (T + 1) ÷ 2) / ifelse(inverse, -scale_base, scale_base)
    size = Unsqueeze(Pow(rate, Unsqueeze(power, axis=1)), axis=0)
    y = RotaryEmbedding(Rearrange(x, [N, T, H, C], [N, T, (H, C)]), Expand(c .* size, [N, T, C / 2]),
                        Expand(s .* size, [N, T, C / 2]); heads=H, interleaved=true)
    y = Rearrange(y, [N, T, (H, C)], [N, T, H, C])
}

layer Dilate(x: [N, T, H, C]; segment: int, rate: int) -> (y: [N, B, R, G, L, C]) {
    """
    Cuts the text into segments and keeps every `rate`th place of each. The heads are `R = rate`
    groups of `G`; group `i` keeps the places `i, i + rate, ...` of a segment.
    """
    let R = rate
    let S = rate                                               # the group of a head
    let G = H / rate
    let B = (T + segment - 1) ÷ segment
    let L = (segment + rate - 1) ÷ rate
    x = Pad(x, pads=(0, 0, 0, 0, 0, B * segment - T, 0, 0))
    x = Rearrange(x, [N, (B, segment), H, C], [N, B, segment, H, C])
    x = Pad(x, pads=(0, 0, 0, 0, 0, 0, 0, L * rate - segment, 0, 0))
    x = Rearrange(x, [N, B, (L, R), (S, G), C], [N, B, (R, S), G, L, C])
    y = Gather(x, arange(R) * (R + 1), axis=2)
}

layer Spread(x: [N, B, R, G, L, C]; length: int, segment: int, empty: float)
    -> (y: [N, length, H, C]) {
    """The inverse of `Dilate`: places that a head did not keep get the value `empty`."""
    let H = R * G
    let S = R
    own = Reshape(Unsqueeze(arange(R), axis=1) .== arange(R), [R, R, 1, 1, 1])
    x = Where(own, Unsqueeze(x, axis=3), empty)                # [N, B, R, S, G, L, C]
    x = Rearrange(x, [N, B, R, S, G, L, C], [N, B, (L, R), (S, G), C])[:, :, 0:segment]
    y = Rearrange(x, [N, B, segment, H, C], [N, (B, segment), H, C])[:, 0:length]
}

layer DilatedAttention(x: [N, T, D]; heads: int, segments: (int...), rates: (int...),
                       scale_base: float) -> (y: [N, T, D]) {
    """
    Dilated attention (paper §2.2 and 2.3). Every pair of a segment length and a rate gives a
    causal attention among the places that a head keeps. The results are added with the weights
    `s_i / Σ s`, where `s_i` is the sum below the fraction of the softmax of pattern `i`, which
    equals one softmax over the keys of all patterns.
    """
    let C = D / heads
    q = Rearrange(Linear(x, out=D), [N, T, (heads, C)], [N, T, heads, C])
    k = Rearrange(Linear(x, out=D), [N, T, (heads, C)], [N, T, heads, C])
    v = Rearrange(Linear(x, out=D), [N, T, (heads, C)], [N, T, heads, C])
    q = XPos(q; scale_base, inverse=false)
    k = XPos(k; scale_base, inverse=true)
    (results, sums) = for i in 0:len(segments) {
        let segment = segments[i]
        let rate = rates[i]
        scores = Dilate(q; segment, rate) * Dilate(k; segment, rate)' * C^-0.5
        scores = scores .+ CausalMask(; rows=(segment + rate - 1) ÷ rate)()
        top = Max(scores, axes=-1, keepdims=true)
        log_sum = top + log(Sum(exp(scores .- top), axes=-1, keepdims=true))
        o = exp(scores .- log_sum) * Dilate(v; segment, rate)
        yield (Spread(o; length=T, segment, empty=0.0),
               Spread(log_sum; length=T, segment, empty=-inf))
    }
    y = Sum(Stack(results..., axis=0) .* Softmax(Stack(sums..., axis=0), axis=0), axes=0)
    y = Linear(LayerNorm(Rearrange(y, [N, T, heads, C], [N, T, (heads, C)])), out=D)
}

model LongNet(@dtype(:int64) ids: [N, T]; vocab: int = 100256, dim: int = 768, layers: int = 12,
              heads: int = 12, hidden: int = 3072,
              segments: (int...) = (2048, 4096, 8192, 16384, 32768),
              rates: (int...) = (1, 2, 4, 6, 12), scale_base: float = 512.0)
    -> (logits: [N, T, vocab]) {
    """
    The LongNet of the experiments (paper §4 and Table 3), a decoder with the additional norms of
    MAGNETO before the last matrix of the attention and of the network. `logits[:, t]` scores the
    token after `ids[:, t]`.

    Args:
        segments: segment lengths of the attention patterns.
        rates: dilation rates of the patterns; each divides `heads`.
    """
    assert len(segments) == len(rates), "every segment length needs a rate"
    param words: [vocab, dim]
    h = Gather(words, ids)
    for i in 0:layers {
        h = h + DilatedAttention(LayerNorm(h); heads, segments, rates, scale_base)
        inner = GELU(Linear(LayerNorm(h), out=hidden))
        h = h + Linear(LayerNorm(inner), out=dim)
    }
    logits = Linear(LayerNorm(h), out=vocab, use_bias=false)
}
```

- **Fidelity:** faithful to the released code at the size of Table 3, for texts of any length; the
  block fills the last segment of every pattern with zeros. The attention maps of all patterns are
  computed in full, so the longest segments need much memory; `segments` and `rates` can be set
  shorter. Left out: the distribution over devices, blockwise causal attention and generation.
- **Phases of the heads:** the paper gives head `j` the phase `j mod r`, the code gives it to groups
  of neighbouring heads. The block follows the code.
- **Checked:** there are no released weights. With random weights at two small sizes the scores
  differ by at most 3.2e-6 (range -5 to 7) from one softmax per head and token over the keys of all
  patterns, which the paper calls equivalent (§2.2), with texts of 5 to 24 tokens and a segment
  length that is no multiple of its rate.
- **Parameters:** 239,141,376: 12 blocks of 7,095,552, token table and output layer with 76,996,608
  each. The names 125M to 2.7B of Table 4 fit models with a vocabulary of about 50,000 tokens and
  one shared table; the code does not share it by default.
- **Std ops:** `RotaryCache`, `Unsqueeze`, `arange`, `Pow`, `RotaryEmbedding`, `Rearrange`,
  `Expand`, `Pad`, `Gather`, `Reshape`, `Where`, `Linear`, `CausalMask`, `Max`, `log`, `Sum`, `exp`,
  `Stack`, `Softmax`, `LayerNorm`, `GELU`.
- **Local layers:** `XPos`, `Dilate` and `Spread` (selection of the places and its inverse) and
  `DilatedAttention`.
- **ONNX:** exports with `sinnd-onnx`: 5,139 nodes.

## References

- **Paper:** Jiayu Ding, Shuming Ma, Li Dong, Xingxing Zhang, Shaohan Huang, Wenhui Wang, Nanning
  Zheng, Furu Wei, "LongNet: Scaling Transformers to 1,000,000,000 Tokens", 2023.
  <https://arxiv.org/abs/2307.02486>
- **Code:** <https://github.com/microsoft/torchscale>
- **Reference implementation:** `LongNetDecoder` in `torchscale/model/LongNet.py` of the same
  repository
- **Further reading:** Hongyu Wang et al., "Foundation Transformers", 2022 (MAGNETO)
  <https://arxiv.org/abs/2210.06423>; Yutao Sun et al., "A Length-Extrapolatable Transformer", ACL
  2023 (XPOS) <https://arxiv.org/abs/2212.10554>; Wenhui Wang et al., "When an Image is Worth 1,024
  x 1,024 Words: A Case Study in Computational Pathology", 2023 (LongViT)
  <https://arxiv.org/abs/2312.03558>
