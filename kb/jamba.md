---
name: Jamba
aliases: [Jamba-v0.1, Jamba-1.5, Jamba2]
authors: [Opher Lieber, Barak Lenz, Hofit Bata, Gal Cohen, Jhonathan Osin, et al.]
organization: [AI21 Labs]
published: 2024-03-28
venue: ICLR 2025
field: language
fields: [sequence]
tags: [transformer, mamba, ssm, selective-scan, moe, hybrid, no-positional-encoding]
parameters:
  Jamba-v0.1: 52B / 12B
  Jamba-1.5-Mini: 52B / 12B
  Jamba-1.5-Large: 398B / 94B
  Jamba2 3B: 3.0B
license: Apache-2.0 (Jamba-v0.1, Jamba2), Jamba Open Model License (Jamba-1.5)
sinnd: faithful
---

# Jamba

Jamba is a language model with one attention layer for seven Mamba layers and a mixture of experts
in every other layer. Its cache for keys and values takes 4 GB for 256K tokens, an eighth of that of
Mixtral 8x7B, and 12B of its 52B parameters are active per token. The authors call it the first
production-grade hybrid of attention and state space layers.

## Purpose and applications

A Transformer needs a cache that grows with the text and computes on all of it for every new token;
a pure state space model runs in linear time but is weaker at learning from examples in the text.
Jamba mixes the two and adds experts for more capacity. The size was chosen such that the model fits
on one GPU with 80 GB in 8 bits, with texts of up to 140K tokens. It is used for work with long
documents, such as question answering and retrieval-augmented generation.

## Key innovations

- **Attention and Mamba layers in a fixed ratio** (§2, §6.1): with one attention layer for seven
  Mamba layers the hybrid is better than a pure Transformer and a pure Mamba model of the same size,
  and as good as with one for three. Pure Mamba fails at some tasks because it does not follow the
  format of the examples in the text; the hybrid does.
- **Mixture of experts in a hybrid** (§6.3): 16 experts in every second layer, two per token,
  improve all results at 7B parameters.
- **No positions** (§6.5): with rotary positions in the attention layers the results are about the
  same, so there are none; the Mamba layers before the attention seem to provide the order.
- **Norms inside Mamba** (§6.4): RMS norms on activations inside the Mamba layers prevent the spikes
  of the loss that occurred at the full size.

## Architecture

Reference variant: Jamba-v0.1, 32 layers of width 4,096, four times the same block of eight layers.
Layer 4 of every block (counted from 0) is attention, the others are Mamba. The odd layers have
experts.

| Stage | Operation | Output shape |
|---|---|---|
| Input | token ids, 65,536 tokens | `[N, T]` |
| Embedding | learned 65,536 x 4,096 table | `[N, T, 4096]` |
| 28 Mamba layers | RMS norm; linear to 8,192 channels and a gate; causal depthwise convolution over 4 tokens, SiLU; selective scan with 16 values per channel; gate, linear, residual | `[N, T, 4096]`, state `[N, 8192, 16]` |
| 4 attention layers | RMS norm; 32 queries and 8 keys and values of 128 channels, linear, residual | `[N, T, 4096]` |
| every layer | RMS norm; SwiGLU 4,096 → 14,336 → 4,096, or 16 of them, of which the router takes 2 per token; residual | `[N, T, 4096]` |
| Output | RMS norm, linear 4,096 → 65,536 | `[N, T, 65536]` |

The Mamba layer is that of [Mamba](mamba.md) with an RMS norm on the inputs of the step size, on `B`
and on `C`. The router multiplies the outputs of the two experts by their probabilities under a
softmax over all 16 and does not rescale them to the sum 1, unlike [Mixtral](mixtral.md).

**Jamba-1.5-Large** has nine such blocks of width 8,192 with 64 queries and 8 keys and values.
**Jamba2 3B** has 28 layers of width 2,560 without experts, attention in the layers 7 and 21 only,
one key and value for 20 queries, and one table for input and output.

## Features

- **Context:** 256K tokens; trained with texts of up to 1M tokens.
- **Small cache:** 4 GB for the keys and values of 256K tokens in 16 bits; Mixtral needs 32 GB and
  Llama 2 7B 128 GB (Table 1). In addition every Mamba layer has a state of fixed size.
- **Tokenizer:** BPE with 65,536 tokens, every digit is a token of its own.
- **Checkpoints:** Jamba-v0.1 is a base model. Jamba-1.5 (Mini and Large, with later versions 1.6
  and 1.7) and Jamba2 (3B and Mini) are tuned for instructions; Jamba Reasoning 3B has the
  architecture of Jamba2 3B.
- **Implementation:** `transformers` and vLLM support the models; fast inference needs the kernels
  of Mamba.

## Compute and data

- **Training data:** in-house data set of web pages, books and code up to March 2024; the number of
  tokens is not reported.
- **Training cost:** NVIDIA H100 GPUs, number and time not reported.
- **Results** (Table 2): Jamba-v0.1 is about as good as Mixtral 8x7B: HellaSwag 87.1 (Mixtral 86.7),
  WinoGrande 82.5 (81.2), ARC-Challenge 64.4 (66), MMLU 67.4 (70.6), BBH 45.4 (50.3), GSM8K 59.9
  (60.4), HumanEval 29.3 (34.8). On question answering over long texts the average F1 is 0.44
  against 0.43.
- **Speed:** with a context of 128K tokens three times the throughput of Mixtral on four A100 GPUs;
  with short texts about the same.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Jamba-1.5-Mini | 2024 | Size of Jamba-v0.1, tuned for instructions | — |
| Jamba-1.5-Large | 2024 | 72 layers of width 8,192; 398B parameters, 94B active | — |
| Jamba2 3B | 2026 | 28 layers, two of them attention, without experts (second model of the block) | — |
| Granite 4.0 H-Small | 2025 | IBM's hybrid with 4 attention layers and 36 of Mamba-2, 72 experts of which 10 are chosen, and a shared one; 32B parameters | — |
| Nemotron-H | 2025 | Mamba-2 layers and separate layers for the feed-forward networks | [Nemotron-H](nemotron-h.md) |
| Hymba | 2024 | Attention heads and a Mamba head side by side in every layer | [Hymba](hymba.md) |

## Lineage

- **Predecessors:** [Mamba](mamba.md), [Mixtral 8x7B](mixtral.md) (experts), [LLaMA](llama.md) (RMS
  norm, SwiGLU, shared keys and values) and [H3](h3.md), an earlier hybrid with two attention
  layers.
- **Successors:** Jamba-1.5 and Jamba2. Other hybrids with few attention layers are
  [Nemotron-H](nemotron-h.md), [Qwen3-Next](qwen3-next.md) and [Kimi Linear](kimi-linear.md).

## Strengths and weaknesses

### Strengths

- Long texts at low cost: twice the context of Mixtral on one GPU with 80 GB, and three times its
  throughput at 128K tokens.
- Quality of a Transformer with a similar number of active parameters.
- Finds a planted sentence almost everywhere in texts of up to 256K tokens, with only four attention
  layers.

### Weaknesses

- The 52B weights need a large GPU although only 12B are active.
- Behind Mixtral on MMLU, BBH and code.
- Fast inference depends on special kernels for the selective scan.
- Jamba-v0.1 is a plain base model without tuning for instructions or safety.

## SiNND

```sinnd
import std.nn

layer MambaMixer(x: [N, T, D]; states: int, rank: int, eps: float) -> (y: [N, T, D]) {
    """
    Mamba layer: the input times a gate, after a causal depthwise convolution over four tokens,
    SiLU and the selective scan with `states` values per channel. Unlike in Mamba the step size,
    `B` and `C` are normalized before use (paper §3.1).
    """
    param A_log: [2D, states]
    param skip: [2D]
    (u, gate) = Split(Linear(x, out=4D, use_bias=false), (2D, 2D), axis=-1)
    u = SiLU(Conv(u', out=2D, kernel=4, pad=(3, 0), groups=2D)')
    (rate, B, C) = Split(Linear(u, out=rank + 2states, use_bias=false), (rank, states, states),
                         axis=-1)
    delta = Softplus(Linear(RMSNorm(rate; eps), out=2D))
    y = SelectiveScan(u, delta, -exp(A_log), RMSNorm(B; eps), RMSNorm(C; eps))
    y = Linear((y + skip .* u) .* SiLU(gate), out=D, use_bias=false)
}

layer Decoder(x: [N, T, D]; layers: int, heads: int, kv_heads: int, hidden: int, states: int,
              rank: int, attention_every: int, attention_at: int, experts: int, chosen: int,
              eps: float) -> (y: [N, T, D]) {
    """
    Blocks of a mixer and a SwiGLU network, each after an RMS norm, and the final norm. The mixer
    is attention without positions in layer `attention_at` of every `attention_every` layers and
    Mamba in the others. With `experts` every second network is a mixture of experts, of which
    the router takes `chosen`; their weights are not rescaled to the sum 1.
    """
    for i in 0:layers {
        h = RMSNorm(x; eps)
        if i % attention_every == attention_at {
            x = x + MultiHeadAttention(h; heads, kv_heads, causal=true, use_bias=false)
        } else {
            x = x + MambaMixer(h; states, rank, eps)
        }
        h = RMSNorm(x; eps)
        if experts > 1 && i % 2 == 1 {
            x = x + MixtureOfExperts(h; experts, k=chosen, expert=GatedMLP(; hidden),
                                     normalize=false)
        } else {
            x = x + GatedMLP(h; hidden)
        }
    }
    y = RMSNorm(x; eps)
}

model Jamba(@dtype(:int64) ids: [N, T]; vocab: int = 65536, dim: int = 4096, layers: int = 32,
            heads: int = 32, kv_heads: int = 8, hidden: int = 14336, states: int = 16,
            rank: int = 256, attention_every: int = 8, attention_at: int = 4, experts: int = 16,
            chosen: int = 2, eps: float = 1e-6) -> (logits: [N, T, vocab]) {
    """Jamba-v0.1. `logits[:, t]` scores the token after `ids[:, t]`."""
    param words: [vocab, dim]
    y = Decoder(Gather(words, ids); layers, heads, kv_heads, hidden, states, rank, attention_every,
                attention_at, experts, chosen, eps)
    logits = Linear(y, out=vocab, use_bias=false)
}

model Jamba2(@dtype(:int64) ids: [N, T]; vocab: int = 65536, dim: int = 2560, layers: int = 28,
             heads: int = 20, kv_heads: int = 1, hidden: int = 8192, states: int = 16,
             rank: int = 160, attention_every: int = 14, attention_at: int = 7,
             eps: float = 1e-6) -> (logits: [N, T, vocab]) {
    """
    Jamba2 3B: two attention layers, no experts, and the output layer is the token table.
    """
    param words: [vocab, dim]
    y = Decoder(Gather(words, ids); layers, heads, kv_heads, hidden, states, rank, attention_every,
                attention_at, experts=1, chosen=1, eps)
    logits = y * words'
}

model Jamba2Generate(@dtype(:int64) prompt: [N, P]; vocab: int = 65536, dim: int = 2560,
                     layers: int = 28, heads: int = 20, kv_heads: int = 1, hidden: int = 8192,
                     states: int = 16, rank: int = 160, attention_every: int = 14,
                     attention_at: int = 7, eps: float = 1e-6, max_new: int = 128,
                     eos: int = 519) -> (output: [N, P + max_new]) {
    """
    Continues every prompt with the most probable tokens until <|im_end|> or by `max_new` tokens.
    The prompts of a batch have the same length.
    """
    param words: [vocab, dim]
    let decoder = Decoder(; layers, heads, kv_heads, hidden, states, rank, attention_every,
                          attention_at, experts=1, chosen=1, eps)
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

- **Fidelity:** faithful to the released Jamba-v0.1 and Jamba2 3B. Left out: the cache and states
  for generation, and sampling. <|im_end|> ends the text, as in the configuration of the model.
- **Checked:** with the released weights of Jamba2 3B the scores differ by at most 5.8e-5 (range -44
  to 23) from Hugging Face `transformers`, for texts of 1 to 150 tokens, with the same most probable
  token everywhere. `Jamba2Generate` gives the same tokens as `transformers` run on the whole text
  again for every token. `Jamba` with experts agrees with `transformers` to 2.3e-5 at a small size
  with random weights; the released weights of Jamba-v0.1 were not run.
- **Parameters:** 51,570,323,328 for Jamba-v0.1 and 3,029,337,472 for Jamba2 3B, as in the
  checkpoints.
- **Std ops:** `Split`, `Linear`, `SiLU`, `Conv`, `Softplus`, `RMSNorm`, `SelectiveScan`, `exp`,
  `MultiHeadAttention`, `MixtureOfExperts`, `GatedMLP`, `Gather`, `Concat`, `Expand`, `arange`,
  `full`, `All`, `Where`, `ArgMax`, `Unsqueeze`.
- **Local layers:** `MambaMixer` and `Decoder`.
- **ONNX:** all three models export with `sinnd-onnx`: `Jamba` has 3,404 nodes with 28 `Scan` loops
  (3,744 with the loop bodies), `Jamba2` 951 (1,315) and `Jamba2Generate` 24 (1,334). The weights
  exceed the 2 GiB of a protobuf file and need `--external-data`. The export computes all 16 experts
  for every token.

## References

- **Paper:** Opher Lieber, Barak Lenz, Hofit Bata, Gal Cohen, Jhonathan Osin, et al., "Jamba: A
  Hybrid Transformer-Mamba Language Model", 2024. <https://arxiv.org/abs/2403.19887>. The version at
  ICLR 2025, "Jamba: Hybrid Transformer-Mamba Language Models", describes Jamba-1.5:
  <https://proceedings.iclr.cc/paper_files/paper/2025/hash/a9ed43fa31dc8b4a7d7a673d713dcb5f-Abstract-Conference.html>
- **Code:** not published; the weights are at <https://huggingface.co/ai21labs/Jamba-v0.1> and
  <https://huggingface.co/ai21labs/AI21-Jamba2-3B>
- **Reference implementation:** Hugging Face `transformers` (`JambaForCausalLM`)
- **Further reading:** Jamba Team, "Jamba-1.5: Hybrid Transformer-Mamba Models at Scale", 2024.
  <https://arxiv.org/abs/2408.12570>
