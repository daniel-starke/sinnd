---
name: Linformer
aliases: [Linformer self-attention]
authors: [Sinong Wang, Belinda Z. Li, Madian Khabsa, Han Fang, Hao Ma]
organization: [Facebook AI]
published: 2020-06-08
field: language
fields: [sequence]
tags: [transformer, self-attention, linear-attention, low-rank, efficient-attention, long-context, language-model, masked-language-model, bert]
parameters:
  Linformer (n=512, k=256): 162M
  Linformer (n=512, k=256, headwise sharing): 128M
  Linformer (n=512, k=256, key-value sharing): 126M
  Linformer (n=512, k=256, layerwise sharing): 125M
license: MIT
sinnd: faithful
---

# Linformer

Linformer makes self-attention linear in the sequence length by a low-rank factorisation: two
learned matrices project the keys and values of every head from `n` sequence positions to `k`
positions before the softmax, so the context map is `n × k` instead of `n × n`. The paper first
measures that the attention matrix is low rank in pretrained transformers, then shows that a
RoBERTa-base model with `n = 512, k = 256` matches its dense baseline on GLUE and IMDB.

## Purpose and applications

The Transformer's cost is quadratic in the context because every one of the `n` queries is compared
with all `n` keys. Sparse patterns and hashing cut the exponent, but the paper cites a 2% accuracy
drop for a 20% speed-up in blockwise sparse attention (Qiu et al., 2019), and Reformer's LSH only
pays off above 2,048 tokens (§1). The paper asks whether the quadratic operation is needed at all.
Its answer comes from a spectral analysis of the context mapping matrix `P = softmax(QKᵀ/√d)` of
RoBERTa-base and RoBERTa-large on Wiki103 and IMDB (Fig. 1): the singular values decay in a long
tail at every layer and head, so most of `P` lies in its first few singular directions, and the
higher layers are lower rank than the lower ones. Theorem 1 turns this into a statement — a
rank-`Θ(log n)` approximation suffices with high probability — and Eq. (7) builds it without the SVD
that Eq. (6) would need.

The result is a drop-in attention layer for encoders with a fixed input length: the same block,
trained on the same corpus, reaches the dense model's downstream accuracy at `k = 256`, while time
and memory grow linearly with `n`. At 65,536 tokens and `k = 128` it is 20× faster and allows a 60×
larger batch (Table 3, layerwise sharing on one 16 GB V100).

## Key innovations

- **Self-attention is low rank**: the spectrum of `P` over 10,000 sentences decays fast at every
  layer, head and task, and faster in higher layers; Theorem 1 bounds the error of a rank-`k`
  approximation with `k = Θ(log n)` (Eq. (3)).
- **Linear self-attention without an SVD**: two linear maps `E_i, F_i ∈ R^{n×k}` shrink the keys
  `K W_K^i` and values `V W_V^i` of head `i` to `k` positions before the product, so
  `P̄ = softmax(Q W_Q^i (E_i K W_K^i)ᵀ/√d)` is `n × k` and `P̄ (F_i V W_V^i)` costs `O(nk)` (Eq.
  (7), Fig. 2). `k` can be a constant independent of `n` (Theorem 2), unlike the rank bound of
  Theorem 1.
- **Sharing the projections** (§4, additional efficiency techniques): `E_i` and `F_i` can be shared
  across heads (2 matrices per layer), additionally between keys and values (1 per layer), or across
  the whole model (1 matrix) — 24, 12 and 1 distinct matrices in a 12-layer, 12-head model (§4)
  against 288 without sharing. At `k = 256` the single-matrix variant scores best on the paper's
  average (Table 2).
- **Non-uniform projected dimension**: because higher layers are lower rank, `k` can shrink with
  depth; the projections may also be replaced by pooling or a strided convolution.

## Architecture

The model is the RoBERTa-base encoder with its self-attention replaced by Eq. (7). The reference
variant of §5 is `n = 512`, `k = 256`, 12 layers, 12 heads of 64 dims, a 3,072-wide feed-forward
network and the 50,265-token RoBERTa byte-level BPE vocabulary, pre-trained with the masked-LM
objective on BookCorpus plus English Wikipedia. The official code is a fairseq example that reuses
RoBERTa's encoder and replaces only its attention module, so everything but the projections is
RoBERTa.

| Stage | Operation | Output shape |
|---|---|---|
| Input | byte-level BPE ids of one sequence (`<s>` first), `n = 512` | `[N, 512]` |
| Embedding | 50,265 × 768 word table plus a 514 × 768 position table, read from row 2 (no segment embedding), and a layer norm | `[N, 512, 768]` |
| 12 blocks | post-norm self-attention over `k = 256` projected key/value positions (12 heads × 64), then the 3,072-wide GELU network, each with residual and layer norm | `[N, 512, 768]` |
| Masked-LM head | 768 × 768 dense, GELU, layer norm, decoder tied to the word table plus a bias | `[N, 512, 50265]` |

Within a layer, queries keep the full length `n`, only keys and values are projected: every query
attends to the same `k` projected positions, so the layer is not causal and has no autoregressive
form.

## Features

- Linear time and memory in the sequence length for a fixed `k`; the `n × n` matrix never exists.
- Fixed input length: `E_i` and `F_i` have one row per position, so a trained model is tied to the
  length it was trained with; the official code slices the matrix to the current length
  (`compress_k.weight[:, 0:tgt_len]`).
- Encoder only: the paper's models are masked-LM encoders fine-tuned per task; there is no causal or
  generation path.
- Quality is set by `k`, not by the ratio `n/k`: pretraining perplexity at `k = 256` is about the
  same for `n` from 512 to 4,096 (Fig. 3d), and a model trained at 1,024 matches one at 512 (Table
  2).
- Parameter overhead is small: 24 matrices of `n × k` per layer without sharing (37.7M at the
  reference geometry), two per layer with headwise sharing (3.1M), one per layer with key-value
  sharing (1.6M) and a single matrix for the whole model with layerwise sharing (0.13M).
- The authors released the training code as a fairseq example (`examples/linformer`), but no
  checkpoints, so every number of the paper has to be re-trained to be reproduced.

## Compute and data

- **Training data:** BookCorpus plus English Wikipedia, 3,300M words, the BERT pre-training corpus.
- **Training cost:** masked-LM pre-training on 64 Tesla V100 GPUs for 250,000 updates, for the
  baselines and every Linformer variant alike; the paper notes that a Linformer update is faster, so
  the same update count takes less wall-clock time.
- **Results:** dev-set accuracy with `n = 512, k = 256` (Table 2): SST-2 93.2, IMDB 94.0, QNLI 90.6,
  QQP 90.5, average 92.08, against 92.25 for RoBERTa-base, 91.90 for BERT-base and 90.45 for
  distilled BERT; with layerwise sharing 92.30. Inference at `n = 512, k = 128` is 1.5× faster with
  a 1.7× larger batch, and the gains grow with `n` to 20× time and 60× memory at 65,536 tokens with
  `k = 128` (Table 3).

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| `k = 128` | 2020 | half the projected dimension at `n = 512`: 91.75 average, 1.5× faster inference | — |
| Headwise sharing | 2020 | one `E` and one `F` per layer shared by all heads (Fig. 3c), the default of the official code | — |
| Key-value sharing | 2020 | headwise sharing with `E_i = F_i`: 92.03 average | — |
| Layerwise sharing | 2020 | a single matrix for all layers, heads, keys and values: 125M, 92.30 average | — |
| Non-uniform `k` | 2020 | a smaller projected dimension in higher layers, by their lower rank (Fig. 1) | — |
| `n = 1024` | 2020 | pretraining and fine-tuning at twice the length with `k = 256`: 91.90 average | — |
| Nyströmformer | 2021 | Nyström landmarks approximate the softmax matrix instead of projecting keys | — |
| Performer | 2020 | positive random features map the softmax kernel instead of projecting positions | [Linear Transformer](linear-transformer.md) |
| Longformer | 2020 | sliding window plus global tokens on a full softmax, no low-rank assumption | [Longformer](longformer.md) |

## Lineage

- **Predecessors:** [Transformer](transformer.md) (the block and the attention it factorises),
  [BERT](bert.md) and RoBERTa (the encoder, corpus and objective the model is built from),
  [Sparse Transformer](sparse-transformer.md) and [Reformer](reformer.md) (the efficient-attention
  line whose accuracy/speed trade-off the paper measures).
- **Successors:** Nyströmformer and the low-rank and kernel view of attention;
  [Linear Transformer](linear-transformer.md) and Performer (feature maps rather than position
  projections); with `k = n` and identity projections, Eq. (7) is the ordinary scaled dot-product
  attention.

## Strengths and weaknesses

### Strengths

- The cheapest linear attention to implement: two `n × k` matrices per head and the ordinary softmax
  attention afterwards, no kernels, no hashing and no feature map.
- Quality on par with the dense baseline at `k = 256`, and only half a point below it on the average
  of Table 2 at `k = 128`.
- Sharing brings the overhead to a single `n × k` matrix for the whole model, and the projections
  can be inspected as a fixed `n → k` mixing of positions.
- Inference time and memory grow linearly and the batch size grows accordingly, which matters most
  at the long lengths where the dense model runs out of memory first (Table 3).

### Weaknesses

- The model is tied to a maximum sequence length: `E_i` and `F_i` have one row per position, and a
  different `n` needs a new model or a sliced projection.
- No autoregressive form: every query reads the projected keys of the whole sequence, so a causal
  mask over the `k` projected positions is not a causal mask over tokens.
- The low-rank assumption is measured on RoBERTa at 512 tokens, and the quality of the Linformer up
  to 4,096 tokens in pre-training and 1,024 in fine-tuning; the 65,536 tokens of the speed
  measurements were random data.
- The projection is data-independent: unlike sparse or kernel attention, it cannot spend capacity
  differently per input, and it discards the sharp, nearly one-hot attention patterns that softmax
  can represent.
- No released weights, so the accuracy of the paper's models cannot be checked without pre-training
  them for 250,000 updates on 64 GPUs.

## SiNND

```sinnd
import std.nn

layer Compress(; length: int, k: int) -> (y: [length, k]) {
    """The matrix that mixes `length` positions into `k` of them; one instance is one matrix."""
    param weight: [length, k]
    y = Identity(weight)
}

layer LowRankAttention(x: [N, length, D]; heads: int, k: int,
                       share: enum(:none, :headwise, :key_value, :layerwise),
                       shared: layer = nothing) -> (y: [N, length, D]) {
    """
    Self-attention over `k` instead of `length` keys (paper, Equation 7): the matrices `E` and `F`
    mix the positions of the keys and values down to `k` of them, so the scores are `[length, k]`.
    `share` says which heads and layers use the same matrices.
    """
    let W = D / heads
    if share == :layerwise {
        E = shared()
        F = E
    } else if share == :key_value {
        param compress: [length, k]
        E = compress
        F = compress
    } else if share == :headwise {
        param compress_k: [length, k]
        param compress_v: [length, k]
        E = compress_k
        F = compress_v
    } else {
        param compress_k: [heads, length, k]
        param compress_v: [heads, length, k]
        E = compress_k
        F = compress_v
    }
    q = Rearrange(Linear(x, out=D), [N, length, (heads, W)], [N, heads, length, W])
    if share == :none {
        # the paper mixes the positions of the keys and values of every head (Equation 7)
        key = E' * Rearrange(Linear(x, out=D), [N, length, (heads, W)], [N, heads, length, W])
        value = F' * Rearrange(Linear(x, out=D), [N, length, (heads, W)], [N, heads, length, W])
    } else {
        # the official code mixes the positions of the text before the projections
        key = Rearrange(Linear(E' * x, out=D), [N, k, (heads, W)], [N, heads, k, W])
        value = Rearrange(Linear(F' * x, out=D), [N, k, (heads, W)], [N, heads, k, W])
    }
    a = Softmax(q * key' / sqrt(W)) * value
    y = Linear(Rearrange(a, [N, heads, length, W], [N, length, (heads, W)]), out=D)
}

layer Encoder(@dtype(:int64) ids: [N, length], words: [V, D]; layers: int, heads: int, k: int,
              hidden: int, positions: int, share: enum(:none, :headwise, :key_value, :layerwise))
    -> (y: [N, length, D]) {
    """
    The encoder of RoBERTa with low-rank attention. Its positions count from 2, one after the
    index 1 that the official code reserves for padding.
    """
    let shared = Compress(; length, k)
    y = Gather(words, ids) .+ Embedding(arange(length + 2, start=2); num=positions, dim=D)
    y = LayerNorm(y)
    for i in 0:layers {
        y = LayerNorm(y + LowRankAttention(y; heads, k, share, shared))
        y = LayerNorm(y + MLP(y; hidden))
    }
}

model Linformer(@dtype(:int64) ids: [N, length]; vocab: int = 50265, dim: int = 768,
                layers: int = 12, heads: int = 12, k: int = 256, hidden: int = 3072,
                length: int = 512, positions: int = 514,
                share: enum(:none, :headwise, :key_value, :layerwise) = :none)
    -> (logits: [N, length, vocab]) {
    """
    Masked language model of the paper §5 at the size of RoBERTa-base, `length` 512 and `k` 256.
    Every text has exactly `length` tokens, since `E` and `F` have one row per position.
    """
    param words: [vocab, dim]
    param output_bias: [vocab]
    y = Encoder(ids, words; layers, heads, k, hidden, positions, share)
    logits = LayerNorm(GELU(Linear(y, out=dim))) * words' .+ output_bias
}

model LinformerClassifier(@dtype(:int64) ids: [N, length]; vocab: int = 50265, dim: int = 768,
                          layers: int = 12, heads: int = 12, k: int = 256, hidden: int = 3072,
                          length: int = 512, positions: int = 514, classes: int = 2,
                          share: enum(:none, :headwise, :key_value, :layerwise) = :none)
    -> (prob: [N, classes]) {
    """Fine-tuned for the classification of a text, from the state of its first token <s>."""
    param words: [vocab, dim]
    y = Encoder(ids, words; layers, heads, k, hidden, positions, share)
    prob = Softmax(Linear(tanh(Linear(y[:, 0], out=dim)), out=classes))
}
```

- **Fidelity:** faithful to Eq. (7) and the RoBERTa-base geometry of §5 at `n = 512, k = 256`. No
  checkpoint was released, so the parameter counts are those of the geometry: 162,445,401 without
  sharing, 127,842,393 with headwise sharing, 126,269,529 with key-value sharing and 124,827,737
  with layerwise sharing, the differences being 288, 24, 12 and 1 matrices of 512 × 256. Of the
  124,696,665 parameters that every variant shares, 38,603,520 are the word table, 394,752 the 514
  positions, 1,536 the layer norm after them, 50,265 the output bias, 12 × 7,087,872 the blocks
  (attention 2,362,368, feed-forward 4,722,432, two layer norms 3,072) and 592,128 the masked-LM
  dense layer with its norm. The classifier has RoBERTa's two-layer head on the first token instead
  of the masked-LM head, 162,395,138 parameters without sharing and with two classes.
- **Sharing:** the hyper-parameter `share` covers the paper's three strategies and the unshared
  case. `:none` gives every head its own pair (`[heads, length, k]`), `:headwise` one pair per
  layer, `:key_value` one matrix per layer for keys and values, and `:layerwise` a single matrix for
  the whole model, passed in as a `layer`-typed hyper-parameter so that all layers share one
  instance. The official code has no unshared variant: `:headwise` is its default
  (`shared_kv_compressed = 0`), `:key_value` is `--shared-kv-compressed` and `:layerwise` is
  `--shared-layer-kv-compressed`.
- **Two orders:** Eq. (7) projects the keys and values of a head first and mixes the positions
  afterwards, which needs one matrix per head; the official code mixes the positions of the layer
  input and projects afterwards, which is why its matrices are shared by the heads. With a shared
  matrix the two orders differ only in how the biases of the projections enter. The block follows
  the paper for `:none` and the code for the three sharing modes.
- **Projections:** the paper's prose writes `E_i, F_i ∈ R^{n×k}`, while Eq. (7) and Figure 2 use
  them as `k × n`; the block stores `[length, k]` and transposes. The matrices have no bias. With
  layerwise sharing the official code creates its `nn.Linear` with a bias of `k` values but never
  reads it, so the block has none.
- **Positions:** the position table has `length + 2` rows and is read from row 2, because fairseq
  counts positions from one after the padding index, which is 1; the embeddings pass through a layer
  norm before the first block.
- **Block:** post-norm encoder block (`x + attn(x)` into a layer norm, then the feed-forward with
  its own norm), exact GELU and layer-norm eps 1e-5, fairseq's default for RoBERTa rather than
  BERT's 1e-12. The word table is tied to the masked-LM decoder, and there is no segment embedding
  and no next-sentence head.
- **Sequence length:** the input is `[N, length]` and not `[N, T]`, because `E` and `F` have one row
  per position; `length` is static, so the graph binds the sequence to it.
- **Left out:** dropout 0.1, which tokens are masked (the input is as given), the tokenizer, the
  non-uniform `k` of §4, the pooling and convolution projections it mentions as alternatives, and
  the frozen projections of the code (`--freeze-compress`).
- **Std ops:** `Identity`, `Rearrange`, `Linear`, `Softmax`, `sqrt`, `Gather`, `Embedding`,
  `arange`, `LayerNorm`, `MLP`, `GELU`, `tanh`.
- **Local layers:** `Compress` (one `length × k` matrix as an instance, so that one instance can be
  shared), `LowRankAttention` (Eq. (7) with the four sharing modes) and `Encoder` (the embeddings
  and the blocks, shared by both models).
- **ONNX:** both models export with `sinnd-onnx` at opset 23 / IR 11 (431 and 433 nodes). No weights
  were released, so a 3-layer, 32-wide copy with random weights was compared in onnxruntime with a
  transcription of the official code, and of Eq. (7) for the unshared projections: the masked-LM
  logits agree within 1.3e-6 and the class probabilities within 1.5e-7 for all four sharing modes.

## References

- **Paper:** Sinong Wang, Belinda Z. Li, Madian Khabsa, Han Fang, Hao Ma, "Linformer: Self-Attention
  with Linear Complexity", 2020. <https://arxiv.org/abs/2006.04768>
- **Code:** <https://github.com/facebookresearch/fairseq/tree/main/examples/linformer> (MIT;
  `linformer_src/modules/multihead_linear_attention.py` holds the projections and the sharing
  options, `models/linformer_roberta.py` the `linformer_roberta_base` architecture)
- **Further reading:** Yi Tay et al., "Efficient Transformers: A Survey", ACM Computing Surveys
  2022, <https://arxiv.org/abs/2009.06732>; Yunyang Xiong et al., "Nyströmformer: A Nyström-Based
  Algorithm for Approximating Self-Attention", AAAI 2021, <https://arxiv.org/abs/2102.03902>;
  Jiezhong Qiu et al., "Blockwise Self-Attention for Long Document Understanding", 2019,
  <https://arxiv.org/abs/1911.02972>
