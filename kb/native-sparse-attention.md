---
name: Native Sparse Attention
aliases: [NSA, MoBA, Mixture of Block Attention, DeepSeek Sparse Attention, DSA]
authors: [Jingyang Yuan, Huazuo Gao, Damai Dai, Junyu Luo, Liang Zhao, et al.]
organization: [DeepSeek-AI, Peking University, University of Washington]
published: 2025-02-16
venue: ACL 2025
field: language
fields: [sequence]
tags: [transformer, decoder-only, sparse-attention, sliding-window-attention, compressed-attention, block-selection, grouped-query-attention, mixture-of-experts, moe, long-context, rotary]
parameters:
  NSA 27B: 27B / 3B
  DeepSeek-V3.2-Exp: 671B / 37B
sinnd: simplified
---

# Native Sparse Attention

Native Sparse Attention (NSA) lets a token read three small sets instead of the whole text: joined
pieces of the text, a few selected blocks of tokens and the last tokens. The model is trained with
it from the start. At 64K tokens attention becomes up to 11.6 times faster for generation and 9
times for reading, without a loss on the benchmarks of the paper. The paper won a best paper award
at ACL 2025.

## Purpose and applications

Most attention weights are nearly 0, but methods that skip them have problems in practice. Many only
work after training and lose accuracy, need as much memory traffic as before because every head
reads other tokens, or select in a way that cannot be trained. NSA is designed for the whole life of
a model: training, reading the prompt and generation. It is meant for language models with long
contexts and reasoning. Mixture of Block Attention, published in the same week, and the later
DeepSeek Sparse Attention solve the same problem in simpler ways.

## Key innovations

- **Three sets with gates** (§3.2): each set has its own keys and values and its own attention.
  Three gates per head, computed from the token, weight the outputs.
- **Compressed tokens** (§3.3.1): a learned map joins each piece of 32 tokens to one key and value.
  A piece starts every 16 tokens, so that neighbors overlap.
- **Selected blocks** (§3.3.2): the attention to the pieces is used again as the importance of
  blocks of 64 tokens; no further scores have to be computed or trained. Heads that share keys and
  values add their scores and read the same 16 blocks.
- **Fit to the hardware** (§3.4): whole blocks are read from memory, and the heads of a group load
  them together.

## Architecture

Reference variant: the 27B model of the paper, 30 layers of width 2,560 with 64 heads in 4 groups.

| Stage | Operation | Output shape |
|---|---|---|
| Input | token ids | `[N, T]` |
| Embedding | learned table | `[N, T, 2560]` |
| 30 layers, attention | queries and keys of 192, values of 128 channels per head | `[N, 64, T, 192]` |
| | compressed: `T / 16` pieces of 32 tokens | `[N, T, 64, 128]` |
| | selected: 16 blocks of 64 tokens | `[N, T, 64, 128]` |
| | window: the last 512 tokens | `[N, T, 64, 128]` |
| | sum with three gates per head, linear layer | `[N, T, 2560]` |
| first layer, network | SwiGLU | `[N, T, 2560]` |
| 29 layers, experts | 6 of 72 experts and 2 shared ones | `[N, T, 2560]` |
| Output | norm and linear layer | `[N, T, vocab]` |

- **Pieces:** a token reads only pieces that end before or at it.
- **Blocks:** the score of a block is the sum of the attention to all pieces that overlap it,
  counted once for each stretch of 16 tokens that both share (eq. 9). The first block and the last
  two are always among the 16.
- **Memory traffic:** a generated token reads `T / 16` pieces, 1,024 selected and 512 recent tokens:
  5,632 instead of 65,536 for a text of 64K tokens (Table 4).

## Features

- Drop-in replacement for attention with grouped keys and values.
- Speedup that grows with the text: 4 times fewer tokens read during generation at 8K, 11.6 times at
  64K.
- No released weights. There are open implementations for Flash Linear Attention and in Triton.
- DeepSeek Sparse Attention is part of the released DeepSeek-V3.2 models.

## Compute and data

- **Training data:** 270B tokens in texts of 8K tokens, then further training and fine-tuning with
  texts of 32K tokens and YaRN.
- **Speed:** at 64K tokens 9.0 times faster forward and 6.0 times faster backward passes than
  FlashAttention-2, both written in Triton, on A100 GPUs. The 11.6 times for generation follow from
  the number of tokens read.
- **Results** (27B models, Tables 1 to 3):

| Benchmark | Full attention | NSA |
|---|:--:|:--:|
| Average of nine general benchmarks | 0.443 | 0.456 |
| MMLU | 0.567 | 0.565 |
| GSM8K | 0.486 | 0.520 |
| LongBench, average | 0.437 | 0.469 |
| AIME 24 after fine-tuning on reasoning, 16K tokens | 0.092 | 0.146 |

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| MoBA | 2025 | Blocks selected by the product of the query and the mean key of a block, no further parameters; can be switched to full attention; 6.5 times faster reading of 1M tokens | — |
| DeepSeek Sparse Attention (V3.2-Exp) | 2025 | A small index network scores single tokens with `ReLU(q k)`; attention reads the best 2,048; added to the trained DeepSeek-V3.1 with 943.7B tokens | [DeepSeek-V3](deepseek-v3.md) |
| Compressed Sparse Attention | 2026 | Joins 4 tokens to one entry and selects entries with the index network | [DeepSeek-V4](deepseek-v4.md) |
| Open implementations | 2025 | One set of keys and values for all three parts; pieces joined by a linear map or by the mean | — |

## Lineage

- **Predecessors:** [Transformer](transformer.md), [Sparse Transformer](sparse-transformer.md) and
  [Longformer](longformer.md) (fixed patterns and windows), InfLLM and Quest (selection of blocks at
  inference), [DeepSeek-V3](deepseek-v3.md) (experts).
- **Successors:** DeepSeek Sparse Attention, [DeepSeek-V4](deepseek-v4.md), [Kimi K3](kimi-k3.md)
  (version 3.1 uses DeepSeek Sparse Attention).

## Strengths and weaknesses

### Strengths

- Faster in training, reading and generation, not only at inference.
- As good as full attention or better on seven of nine general benchmarks and on LongBench.
- The selection needs no scores of its own.

### Weaknesses

- The model has to be trained with it; it cannot be added to a finished one without further
  training.
- Three sets of keys and values, two of which must stay in the cache for the whole text.
- Many settings: length and stride of the pieces, size and number of the blocks, window.
- The keys and values of the whole text are kept, since any block may be selected later. Only the
  number of tokens read shrinks.

## SiNND

```sinnd
import std.nn

layer Compress(x: [N, T, W]; heads: int, length: int, stride: int, block: int)
    -> (y: [N, C, W]) {
    """
    Joins `length` tokens at every `stride`th position to one key or value per head (paper eq. 7)
    with a linear map of the whole piece. Its bias is all that an encoding of the position in the
    piece could add to a linear map. Zeros fill the text up to whole blocks; the pieces that
    contain them are never read.
    """
    let L = (T + block - 1) ÷ block * block
    let C = (T + block - 1) ÷ block * (block ÷ stride)
    text = Concat(x, zeros([N, block + length, W]), axis=1)[:, 0:L + length - stride]
    y = Conv(text'; out=W, kernel=length, stride, groups=heads)'
}

layer SparseAttention(x: [N, T, D], cos_cache: [N, T, R], sin_cache: [N, T, R],
                      piece_cos: [N, C, R], piece_sin: [N, C, R]; heads: int, kv_heads: int,
                      key_dim: int, value_dim: int, length: int, stride: int, block: int,
                      chosen: int, window: int) -> (y: [N, T, D]) {
    """
    Native Sparse Attention (paper §3): the queries read three sets of keys and values, each with
    matrices of its own. *Compressed*: one entry per piece of `length` tokens, all complete ones.
    *Selected*: the tokens of `chosen` blocks of `block` tokens; these are the first block, the
    last two, and those whose pieces got the most attention from the heads that share the keys.
    *Window*: the last `window` tokens. A gate per head and set weights the three outputs.
    """
    let K = kv_heads * key_dim
    let V = kv_heads * value_dim
    let members = heads ÷ kv_heads
    q = Linear(x, out=heads * key_dim, use_bias=false)
    q = RotaryEmbedding(q, cos_cache, sin_cache; heads)
    # compressed tokens
    k = Compress(Linear(x, out=K, use_bias=false); heads=kv_heads, length, stride, block)
    v = Compress(Linear(x, out=V, use_bias=false); heads=kv_heads, length, stride, block)
    k = RotaryEmbedding(k, piece_cos, piece_sin; heads=kv_heads)
    q_heads = Rearrange(q, [N, T, (kv_heads, members, key_dim)],
                        [N, kv_heads, members, T, key_dim])
    k = Rearrange(k, [N, C, (kv_heads, key_dim)], [N, kv_heads, C, key_dim])
    v = Rearrange(v, [N, C, (kv_heads, value_dim)], [N, kv_heads, C, value_dim])
    complete = Unsqueeze(arange(T) + 1, axis=1) .>= arange(C) * stride + length
    scores = q_heads * Unsqueeze(k', axis=2) * key_dim^-0.5
    weights = Softmax(Where(complete, scores, -1e30), axis=-1) .* Where(complete, 1.0, 0.0)
    compressed = Rearrange(weights * Unsqueeze(v, axis=2), [N, kv_heads, members, T, value_dim],
                           [N, T, (kv_heads, members), value_dim])
    # the score of a block is the attention to its pieces, times the strides that both share
    let per_block = block ÷ stride
    let per_piece = length ÷ stride
    let common = for i in 0:per_block + per_piece - 1 {
        yield 1.0 * min(min(i + 1, per_block + per_piece - 1 - i), min(per_block, per_piece))
    }
    attention = Rearrange(Sum(weights, axes=2), [N, kv_heads, T, C], [(N, kv_heads, T), C])
    block_scores = Convolve(Unsqueeze(attention, axis=1),
                            Reshape(const(common), [1, 1, per_block + per_piece - 1]);
                            stride=per_block, pad=(per_piece - 1, 0))
    block_scores = Reshape(block_scores, [N, kv_heads, T, C ÷ per_block])
    block_of_token = FloorDiv(arange(T), block)
    age = Unsqueeze(block_of_token, axis=1) .- arange(C ÷ per_block)
    always = (age .== 0) .| (age .== 1) .| (arange(C ÷ per_block) .== 0)
    block_scores = Where(age .< 0, -inf, Where(always, inf, block_scores))
    (best, _) = TopK(Concat(block_scores, full([N, kv_heads, T, chosen], -inf), axis=-1), k=chosen)
    read = (block_scores .>= best[..., chosen - 1:chosen]) .& (age .>= 0)
    read = Gather(Where(read, 0.0, -inf), block_of_token, axis=-1)
    mask = Where(Unsqueeze(arange(T), axis=1) .>= arange(T), read, -inf)
    mask = Rearrange(Expand(Unsqueeze(mask, axis=2), [N, kv_heads, members, T, T]),
                     [N, kv_heads, members, T, S], [N, (kv_heads, members), T, S])
    # selected blocks
    k = RotaryEmbedding(Linear(x, out=K, use_bias=false), cos_cache, sin_cache; heads=kv_heads)
    v = Linear(x, out=V, use_bias=false)
    selected = ScaledDotProductAttention(q, k, v, mask; heads, kv_heads)
    # sliding window
    k = RotaryEmbedding(Linear(x, out=K, use_bias=false), cos_cache, sin_cache; heads=kv_heads)
    v = Linear(x, out=V, use_bias=false)
    recent = ScaledDotProductAttention(q, k, v; heads, kv_heads, causal=true, window)
    gates = Rearrange(Sigmoid(Linear(x, out=3heads, use_bias=false)), [N, T, (heads, set)],
                      [N, T, heads, set])
    a = gates[..., 0:1] .* compressed
    a = a + gates[..., 1:2] .* Rearrange(selected, [N, T, (heads, value_dim)], [N, T, heads, value_dim])
    a = a + gates[..., 2:3] .* Rearrange(recent, [N, T, (heads, value_dim)], [N, T, heads, value_dim])
    y = Linear(Rearrange(a, [N, T, heads, value_dim], [N, T, (heads, value_dim)]), out=D, use_bias=false)
}

layer Decoder(x: [N, T, D]; layers: int, heads: int, kv_heads: int, key_dim: int, value_dim: int, length: int, stride: int, block: int, chosen: int, window: int, hidden: int, moe_hidden: int, experts: int, active: int, shared: int, theta: float, eps: float) -> (y: [N, T, D]) {
    """
    `layers` layers of sparse attention and a network, each of which reads the normalized stream
    and is added to it, and the final norm. The first network is SwiGLU, the others are mixtures
    of `experts`, of which a token takes `active`, and `shared` experts for all tokens.
    """
    assert length % stride == 0 && block % stride == 0, "`stride` must divide `length` and `block`"
    let C = (T + block - 1) ÷ block * (block ÷ stride)
    (cos_cache, sin_cache) = RotaryCache(Expand(arange(T, step=1.0), [N, T]); dim=key_dim, theta)
    starts = Expand(arange(C, step=1.0) * stride, [N, C])
    (piece_cos, piece_sin) = RotaryCache(starts; dim=key_dim, theta)
    for i in 0:layers {
        x = x + SparseAttention(RMSNorm(x; eps), cos_cache, sin_cache, piece_cos, piece_sin; heads, kv_heads, key_dim, value_dim, length, stride, block, chosen, window)
        h = RMSNorm(x; eps)
        if i == 0 {
            x = x + GatedMLP(h; hidden)
        } else {
            x = x + MixtureOfExperts(h; experts, k=active, expert=GatedMLP(; hidden=moe_hidden), normalize=false, shared=GatedMLP(; hidden=shared * moe_hidden))
        }
    }
    y = RMSNorm(x; eps)
}

model NativeSparseAttention(@dtype(:int64) ids: [N, T]; vocab: int = 129280, dim: int = 2560, layers: int = 30, heads: int = 64, kv_heads: int = 4, key_dim: int = 192, value_dim: int = 128, length: int = 32, stride: int = 16, block: int = 64, chosen: int = 16, window: int = 512, hidden: int = 6912, moe_hidden: int = 1472, experts: int = 72, active: int = 6, shared: int = 2, theta: float = 10000.0, eps: float = 1e-6) -> (logits: [N, T, vocab]) {
    """
    The 27B model of the paper. `logits[:, t]` scores the token after `ids[:, t]`. The paper does
    not give `vocab`, `hidden`, `moe_hidden` and `theta`.

    Args:
        length: tokens per compressed piece, one piece every `stride` tokens.
        chosen: blocks of `block` tokens that a token reads.
        active: experts per token, besides the `shared` ones.
    """
    param words: [vocab, dim]
    y = Decoder(Gather(words, ids); layers, heads, kv_heads, key_dim, value_dim, length, stride, block, chosen, window, hidden, moe_hidden, experts, active, shared, theta, eps)
    logits = Linear(y, out=vocab, use_bias=false)
}

model NativeSparseAttentionGenerate(@dtype(:int64) prompt: [N, P]; vocab: int = 129280, dim: int = 2560, layers: int = 30, heads: int = 64, kv_heads: int = 4, key_dim: int = 192, value_dim: int = 128, length: int = 32, stride: int = 16, block: int = 64, chosen: int = 16, window: int = 512, hidden: int = 6912, moe_hidden: int = 1472, experts: int = 72, active: int = 6, shared: int = 2, theta: float = 10000.0, eps: float = 1e-6, max_new: int = 128, eos: int = 1) -> (output: [N, P + max_new]) {
    """
    Continues every prompt with the most probable tokens until the end token or by `max_new`
    tokens. The prompts of a batch have the same length.
    """
    param words: [vocab, dim]
    let decoder = Decoder(; layers, heads, kv_heads, key_dim, value_dim, length, stride, block, chosen, window, hidden, moe_hidden, experts, active, shared, theta, eps)
    let head = Linear(; out=vocab, use_bias=false)
    tokens = Concat(prompt, Expand(arange(eos + 1, start=eos), [N, max_new]), axis=1)
    ended = full([N], false)
    step = arange(P + 1, start=P)
    while !All(ended), max=max_new {
        # the causal decoder reads the whole text again instead of keeping keys and values
        y = Gather(decoder(Gather(words, tokens)), step[0] - 1, axis=1)
        token = Where(ended, eos, ArgMax(head(y), axis=-1))
        tokens = Where(arange(P + max_new) .== step, Unsqueeze(token, axis=1), tokens)
        ended = ended .| (token .== eos)
        step = step + 1
    }
    output = tokens
}
```

- **Fidelity:** simplified, since the paper leaves parts open and there is no official code. From
  the paper are the attention with all its sizes and the number of layers, heads and experts. Chosen
  here are RMS norms, SwiGLU networks, rotary positions with base 10,000, softmax scores of the
  experts, a vocabulary of 129,280 tokens and expert networks of width 1,472, with which the model
  has 27B parameters.
- **Attention:** the paper computes a piece and the gates by an MLP. The block has one linear layer
  for each, as the open implementations. The encoding of the position in a piece, which the paper
  adds to the tokens, is the bias of this layer: a linear map turns it into a constant. The key of a
  piece has the position of its first token. Equation 9 is read as the overlap of blocks and pieces,
  for which its index has to count from 1.
- **Checked:** against a transcription of equations 5 to 12 that computes one query at a time, at
  three small sizes with random weights: the scores differ by at most 1.6e-5 (range -6 to 6) for
  texts of 1 to 61 tokens, and 12 generated texts are equal. Blocks with exactly the same score at
  the limit are all read.
- **Parameters:** 27,067,975,680, of which the experts are 24.3B. The experts that one token uses
  have 2.6B, about the 3B active parameters of the paper; with attention, the token table and the
  output layer they are 5.4B.
- **Std ops:** `Concat`, `zeros`, `Conv`, `Linear`, `RotaryEmbedding`, `Rearrange`, `Unsqueeze`,
  `arange`, `Softmax`, `Where`, `min`, `Sum`, `Convolve`, `Reshape`, `const`, `FloorDiv`, `TopK`,
  `full`, `Gather`, `Expand`, `ScaledDotProductAttention`, `Sigmoid`, `RotaryCache`, `RMSNorm`,
  `GatedMLP`, `MixtureOfExperts`, `All`, `ArgMax`.
- **Local layers:** `Compress`, `SparseAttention` and `Decoder`.
- **ONNX:** both models export with `sinnd-onnx`: `NativeSparseAttention` has 23,811 nodes and
  `NativeSparseAttentionGenerate` 23 around one `Loop`. The selection is a mask, and all experts
  compute all tokens, so that the export saves no computation. The weights exceed the 2 GiB of a
  protobuf file and need `--external-data`.

## References

- **Paper:** Jingyang Yuan, Huazuo Gao, Damai Dai, Junyu Luo, Liang Zhao, et al., "Native Sparse
  Attention: Hardware-Aligned and Natively Trainable Sparse Attention", ACL 2025.
  <https://arxiv.org/abs/2502.11089>
- **Code:** no official code. DeepSeek Sparse Attention:
  <https://github.com/deepseek-ai/DeepSeek-V3.2-Exp>
- **Reference implementation:** <https://github.com/XunhaoLai/native-sparse-attention-triton> and
  <https://github.com/fla-org/native-sparse-attention> (both unofficial)
- **Further reading:** Enzhe Lu, Zhejun Jiang, Jingyuan Liu, Yulun Du, et al., "MoBA: Mixture of
  Block Attention for Long-Context LLMs", 2025 <https://arxiv.org/abs/2502.13189>; DeepSeek-AI,
  "DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models", 2025
  <https://arxiv.org/abs/2512.02556>
