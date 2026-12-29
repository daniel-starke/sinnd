---
name: Sparsely-gated mixture of experts
aliases: [MoE layer, Sparse MoE, Noisy top-k gating, Outrageously large neural networks]
authors: [Noam Shazeer, Azalia Mirhoseini, Krzysztof Maziarz, Andy Davis, Quoc Le, et al.]
organization: [Google Brain, Jagiellonian University]
published: 2017-01-23
venue: ICLR 2017
field: fundamental
fields: [language]
tags: [moe, conditional-computation, gating, top-k, lstm, language-model]
parameters:
  MoE-32 (1B Word): 0.9B
  MoE-4096-h (1B Word): 5.1B
  MoE-131072-h (100B words): 137.7B
  MoE 2048 experts (WMT'14): 8.7B
sinnd: simplified
---

# Sparsely-gated mixture of experts

A layer of many feed-forward *experts* and a trainable gating network that sends each input to only
a few of them (noisy top-k gating), so the parameter count grows by orders of magnitude while the
computation per example stays almost constant. Shazeer et al. (2017) placed it between LSTM layers
and trained models with up to 137 billion parameters; the same layer, in transformers, now powers
most of the largest language models.

## Purpose and applications

Built to raise model capacity without raising the cost per token: conditional computation, in
which parts of the network are active only for some examples, had been proposed for years but
never delivered large gains on real hardware. The paper made it work for language modeling and
machine translation. Sparse MoE layers replace the dense feed-forward blocks of transformers in
[Switch Transformer](switch-transformer.md), GShard, GLaM, [Mixtral](mixtral.md),
[DeepSeek-V3](deepseek-v3.md), [Qwen3](qwen3.md), [gpt-oss](gpt-oss.md) and
[Llama 4](llama-4.md), and appear in vision (V-MoE) and recommendation ([MMoE](mmoe.md)).

## Key innovations

- **Noisy top-k gating**: `G(x) = Softmax(KeepTopK(H(x), k))` with `H(x) = x W_g +
  StandardNormal() ⊙ Softplus(x W_noise)`; only the `k` experts with nonzero gates are evaluated.
  The trainable noise helps load balancing; `W_g` and `W_noise` start at zero.
- **Balancing losses**: an importance loss (squared coefficient of variation of the summed gates)
  and a smooth load loss keep all experts in use, avoiding the collapse onto a few favored experts.
- **Hierarchical MoE**: a primary gate picks groups and a secondary gate per group picks experts,
  `y = Σ_i Σ_j G_primary(x)_i G_i(x)_j E_ij(x)`, for up to 131,072 experts.
- **Making it efficient**: the batch of every expert is gathered across data-parallel replicas
  and time steps (the layer is applied convolutionally), so each expert sees a large enough batch.

## Architecture

The language models stack an embedding, an LSTM layer, the MoE layer, a second LSTM layer and a
softmax, all 512 wide. Every layer except the softmax has dropout, followed by a residual
connection that adds the layer input; the MoE output passes a sigmoid before dropout. Each expert
is a feed-forward network with one ReLU hidden layer of 1024 units and no biases (1M
parameters); the gate keeps `k = 4` experts (or `k = 2` per level in the hierarchical layers).
Reference variant: MoE-32 on the 1 Billion Word benchmark.

| Stage | Operation | Output shape |
|---|---|---|
| Input | word ids | `[N, T]` |
| Embedding | lookup over 793,471 words, dropout | `[N, T, 512]` |
| LSTM 1 | 512 cells, dropout, residual | `[N, T, 512]` |
| Gating | `x W_g`, softmax over the 4 best of 32 | `[N, T, 32]` |
| MoE | weighted sum of 4 experts 512-1024-512, sigmoid, dropout, residual | `[N, T, 512]` |
| LSTM 2 | 512 cells, dropout, residual | `[N, T, 512]` |
| Output | softmax over the vocabulary | `[N, T, 793471]` |

## Features

- Capacity scales with the number of experts at nearly constant compute per token (about 8M
  multiply-adds per time step for all 1B Word models, excluding the softmax).
- Experts specialize: in the language models, individual experts are selected by syntax and
  semantics of the context.
- Drops into any architecture in place of a dense feed-forward layer; applied "convolutionally" at
  every position.

## Compute and data

- **Training data:** 1 Billion Word benchmark (about 829M words, 793,471-word vocabulary); a 100
  billion word Google News corpus; WMT'14 English-French and English-German.
- **Training cost:** 1B Word: 10 epochs of about 300,000 words per batch (27,000 steps) with Adam;
  WMT'14 En-Fr: 6 days on 64 K40 GPUs for the longer-trained model.
- **Results:** MoE-32: test perplexity 39.7 on 1B Word after 10 epochs (LSTM-2048-512 baseline at
  similar compute: 44.7); MoE-4096-h: 34.1; MoE-143M (more compute per step): 28.0, against 34.7
  for the best published model after 10 epochs. WMT'14: 40.56 BLEU En-Fr and 26.03 BLEU En-De
  ([GNMT](gnmt.md): 39.22 and 24.91).

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Adaptive mixtures of local experts | 1991 | Dense softmax gating over a few expert networks (Jacobs, Jordan, Nowlan, Hinton) | — |
| Hierarchical MoE | 1994 | Tree of gating networks, trained by EM (Jordan and Jacobs) | — |
| Deep mixture of experts | 2013 | Stacked MoE layers in a deep network (Eigen, Ranzato, Sutskever) | — |
| GShard | 2020 | Top-2 MoE feed-forward blocks in transformers, expert capacity, sharding | [Switch Transformer](switch-transformer.md) |
| Switch Transformer | 2021 | Top-1 routing with the unnormalized softmax gate | [Switch Transformer](switch-transformer.md) |
| Expert-choice routing | 2022 | Experts pick their top tokens instead of tokens picking experts | — |
| Soft MoE | 2023 | Experts process weighted averages of tokens, fully differentiable | — |
| Mixtral | 2023 | 8 SwiGLU experts, top-2, softmax over the selected logits | [Mixtral](mixtral.md) |
| DeepSeekMoE | 2024 | Fine-grained experts plus always-active shared experts; sigmoid gates, bias-based balancing in V3 | [DeepSeek-V3](deepseek-v3.md) |

## Lineage

- **Predecessors:** adaptive mixtures of local experts (1991), hierarchical mixtures of experts
  (1994), conditional computation (Bengio et al. 2013), [LSTM](lstm.md) language models.
- **Successors:** [Switch Transformer](switch-transformer.md), [Mixtral](mixtral.md),
  [DeepSeek-V3](deepseek-v3.md), [Qwen3](qwen3.md), [gpt-oss](gpt-oss.md),
  [Llama 4](llama-4.md), [MMoE](mmoe.md), [Time-MoE](time-moe.md).

## Strengths and weaknesses

### Strengths

- Orders of magnitude more parameters at nearly the same cost per example: much better quality per
  FLOP than dense models.
- Experts specialize, and capacity can grow by adding experts.
- Inference reads only the selected experts' weights for each token.

### Weaknesses

- Memory holds all experts; the parameter count, not the active count, decides the hardware.
- Load balancing needs auxiliary losses, noise or capacity limits; dropped or overflowing tokens
  and training instability are common problems.
- All-to-all communication between devices dominates at scale; small batches leave experts
  underused, so serving is harder than for a dense model of the same active size.

## SiNND

```sinnd
import std.nn

layer Expert(x: [B..., D]; hidden: int) -> (y: [B..., D]) {
    """Feed-forward expert: one ReLU hidden layer, no biases (1M parameters at 512-1024-512)."""
    y = Linear(ReLU(Linear(x, out=hidden, use_bias=false)), out=D, use_bias=false)
}

model SparseMixtureOfExperts(@dtype(:int64) tokens: [N, T];
                             vocab: int = 793471, dim: int = 512, experts: int = 32, k: int = 4,
                             hidden: int = 1024, dropout: float = 0.1)
    -> (logits: [N, T, vocab]) {
    """MoE-32 language model: a MoE layer between two LSTM layers, residual connections."""
    x = Dropout(Embedding(tokens; num=vocab, dim), p=dropout)
    x = x + Dropout(LSTM(x, hidden=dim).ys, p=dropout)
    moe = MixtureOfExperts(x; experts, k, expert=Expert(; hidden))
    x = x + Dropout(Sigmoid(moe), p=dropout)
    x = x + Dropout(LSTM(x, hidden=dim).ys, p=dropout)
    logits = Linear(x, out=vocab)
}
```

- **Fidelity:** simplified: the MoE-32 model at inference; the gating noise (`W_noise`) and the
  balancing losses, which only act in training, are left out, and the std `LSTM` carries two bias
  vectors. 37,773,312 parameters outside embedding and softmax (paper: 37.8M) and 851,081,087 in
  total. Every expert is evaluated and weighted by its gate, which gives the same output as the
  sparse dispatch of the paper but not its savings. The hierarchical layers are not shown.
- **Std ops:** `MixtureOfExperts` (router, `TopK`, dense dispatch), `Embedding`, `LSTM`,
  `Dropout`, `Linear`, `ReLU`, `Sigmoid`.
- **Local layers:** `Expert`, since `MLP` has biases.
- **ONNX:** exports with `sinnd-onnx`; with `-D vocab=1000` and `--weights random` it runs in
  onnxruntime (the full vocabulary gives 3.4 GB of random weights).

## References

- **Paper:** Noam Shazeer, Azalia Mirhoseini, Krzysztof Maziarz, Andy Davis, Quoc Le, Geoffrey
  Hinton, Jeff Dean, "Outrageously large neural networks: the sparsely-gated mixture-of-experts
  layer", ICLR 2017. <https://arxiv.org/abs/1701.06538>
- **Code:** Google Brain's Tensor2Tensor, `expert_utils.py` (noisy top-k gating)
  <https://github.com/tensorflow/tensor2tensor/blob/master/tensor2tensor/utils/expert_utils.py>
- **Reference implementation:** PyTorch re-implementation of the sparsely-gated MoE layer
  <https://github.com/davidmrau/mixture-of-experts>
- **Further reading:** Jacobs, Jordan, Nowlan, Hinton, "Adaptive mixtures of local experts", Neural
  Computation 1991, <https://doi.org/10.1162/neco.1991.3.1.79>; Lepikhin et al., "GShard: scaling
  giant models with conditional computation and automatic sharding", 2020,
  <https://arxiv.org/abs/2006.16668>; Fedus, Zoph, Shazeer, "Switch transformers: scaling to
  trillion parameter models with simple and efficient sparsity", JMLR 2022,
  <https://arxiv.org/abs/2101.03961>; Zhou et al., "Mixture-of-experts with expert choice routing",
  NeurIPS 2022, <https://arxiv.org/abs/2202.09368>
