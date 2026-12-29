---
name: Phi
aliases: [Phi-1, Phi-1.5, Phi-2, Phi-3, Phi-4]
authors: [Suriya Gunasekar, Yi Zhang, Jyoti Aneja, Caio César Teodoro Mendes, Allie Del Giorno, et al.]
organization: [Microsoft]
published: 2023-06-20
field: language
tags: [transformer, decoder-only, autoregressive, small-language-model, synthetic-data, rotary, parallel-attention, rmsnorm, swiglu, grouped-query-attention, open-weights]
parameters:
  Phi-1: 1.42B
  Phi-1.5: 1.42B
  Phi-2: 2.78B
  Phi-3-mini: 3.8B
  Phi-3-small: 7B
  Phi-3-medium: 14B
  Phi-3.5-MoE: 42B / 6.6B
  Phi-4: 14.7B
license: MIT
sinnd: faithful
---

# Phi

Small decoder-only language models of Microsoft that rely on the choice of the training data: text
filtered for educational value and text written by larger models. The first ones use a parallel
block like [GPT-NeoX](gpt-neox.md), the models since Phi-3 the block of [LLaMA](llama.md).

## Purpose and applications

Phi-1 was an experiment on Python code: if the training text explains and exercises like a textbook,
how good can a small model become? With 1.3 billion parameters and 7 billion tokens of data it
solved half of the HumanEval problems. Phi-1.5 extends the idea to everyday reasoning and Phi-2 to a
larger model.

Phi-3 and Phi-4 are general models for limited hardware. Phi-3-mini with 4-bit weights takes 1.8 GB
and writes more than 12 tokens per second on a phone. Phi-4 aims at reasoning and mathematics.

## Key innovations

- **Textbook-quality data**: a classifier trained on judgments of GPT-4 keeps the educational part
  of the code found on the web, and GPT-3.5 writes textbooks and exercises. The model trained on
  this needs far less text and computation than others of equal quality (Phi-1).
- **Data for the size of the model**: a small model cannot store many facts, so web text that
  teaches reasoning is preferred over facts such as sports results (Phi-3).
- **Generated data as main ingredient**: Phi-4 mixes about 400 billion tokens from 50 kinds of
  generated data sets into the training and exceeds its teacher GPT-4o in questions on science and
  in competition mathematics.

## Architecture

Two blocks appear in the family. In Phi-1, Phi-1.5 and Phi-2, attention and a GELU network read the
same layer normalization of the block input and are added to it in one sum. All layers have biases,
and 32 channels of every head are rotated by position.

Since Phi-3-mini the models have the block of [Llama 2](llama.md): attention and a SwiGLU network
one after the other, each after an RMSNorm, no biases, and rotation of all channels. The larger
models share key and value heads. Reference variant: Phi-4.

| Stage | Operation | Output shape |
|---|---|---|
| Input | token ids | `[N, T]` |
| Embedding | token table | `[N, T, 5120]` |
| Block x40 | RMSNorm, causal attention, 40 query heads and 10 key and value heads of width 128, rotary positions, residual sum | `[N, T, 5120]` |
| | RMSNorm, SwiGLU network 5120 → 17920 → 5120, residual sum | `[N, T, 5120]` |
| Output | RMSNorm, linear layer | `[N, T, 100352]` |

| Model | Blocks | Width | Query / key heads | Context |
|---|:--:|:--:|:--:|:--:|
| Phi-1, Phi-1.5 | 24 | 2,048 | 32 / 32 | 2,048 |
| Phi-2 | 32 | 2,560 | 32 / 32 | 2,048 |
| Phi-3-mini | 32 | 3,072 | 32 / 32 | 4,096 or 128,000 |
| Phi-3-medium | 40 | 5,120 | 40 / 10 | 4,096 or 128,000 |
| Phi-4 | 40 | 5,120 | 40 / 10 | 16,384 |

## Features

- Small enough for phones and single GPUs.
- Phi-1 and Phi-1.5 are base models; Phi-3 and Phi-4 are released fine-tuned for chats.
- Phi-3-mini uses the vocabulary of Llama 2 with additional tokens (32,064), Phi-4 the one of
  tiktoken (100,352 with padding).
- Mainly English; about 8% of the data of Phi-4 is in other languages.
- All weights under the MIT license.

## Compute and data

- **Training data:** Phi-1: 6 billion tokens of filtered code and under 1 billion of generated
  textbooks, read about 8 times, then 180 million of generated exercises. Phi-1.5: 30 billion
  tokens, mostly generated. Phi-2: 250 billion. Phi-3-mini: 3.3 trillion tokens of filtered web and
  generated text. Phi-4: 9.8 trillion tokens.
- **Training cost:** Phi-1: 4 days on 8 A100 GPUs. Phi-1.5: 1,500 GPU hours. Phi-2: 14 days on 96
  A100 GPUs. Phi-4: 21 days on 1,920 H100 GPUs.
- **Results:** Phi-1: 50.6% on HumanEval. MMLU with 5 examples: Phi-2 56.3%, Phi-3-mini 68.8%,
  Phi-3-small 75.7% and Phi-3-medium 78.0%. Phi-4: 84.8% on MMLU, 80.4% on MATH and 56.1% on GPQA
  (GPT-4o: 88.1%, 74.6% and 50.6%).

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Phi-1-small | 2023 | 350M parameters: 20 blocks of width 1,024; 45% on HumanEval | — |
| Phi-2 | 2023 | 32 blocks of width 2,560, 1.4 trillion training tokens | — |
| Phi-3-mini, -medium | 2024 | Sequential block, RMSNorm, SwiGLU; attention limited to 2,047 tokens in the version for 4,096 | — |
| Phi-3-small | 2024 | GEGLU, sparse attention in every second layer, 7B parameters | — |
| Phi-3.5-MoE | 2024 | Two of 16 experts per token as in [Mixtral](mixtral.md) | — |
| Phi-4-mini | 2025 | 3.8B parameters, 200,064 tokens in the vocabulary, 75% of the channels rotated, shared output layer | — |

## Lineage

- **Predecessors:** [GPT-NeoX](gpt-neox.md) (parallel block with rotary positions), CodeGen
  (tokenizer of the first models), [Llama 2](llama.md) (block since Phi-3).
- **Successors:** Phi-4-mini and Phi-4-multimodal.

## Strengths and weaknesses

### Strengths

- Strong at reasoning, mathematics and code for its size.
- Low memory and energy needs in use.
- Free license.

### Weaknesses

- Few facts: Phi-4 answers only 3.0% of the questions of SimpleQA correctly (GPT-4o: 39.4%).
- Weaker in languages other than English.
- The training data is not public, and generated data carries the limits of the models that wrote
  it.

## SiNND

```sinnd
import std.nn

layer Attention(x: [N, T, D], cos_cache: [N, T, R], sin_cache: [N, T, R]; heads: int,
                kv_heads: int, head_dim: int) -> (y: [N, T, D]) {
    """
    Causal self-attention with rotary positions: groups of `heads / kv_heads` query heads share
    one key and value head (grouped-query attention). No projection has a bias.
    """
    q = Linear(x; out=heads * head_dim, use_bias=false)
    k = Linear(x; out=kv_heads * head_dim, use_bias=false)
    v = Linear(x; out=kv_heads * head_dim, use_bias=false)
    q = RotaryEmbedding(q, cos_cache, sin_cache; heads)
    k = RotaryEmbedding(k, cos_cache, sin_cache; heads=kv_heads)
    a = ScaledDotProductAttention(q, k, v; heads, kv_heads, causal=true)
    y = Linear(a; out=D, use_bias=false)
}

layer DecoderBlock(x: [N, T, D], cos_cache: [N, T, R], sin_cache: [N, T, R]; heads: int,
                   kv_heads: int, head_dim: int, hidden: int, eps: float) -> (y: [N, T, D]) {
    """Attention, then the SwiGLU network; each reads the RMS-normalized residual stream."""
    h = x + Attention(RMSNorm(x; eps), cos_cache, sin_cache; heads, kv_heads, head_dim)
    y = h + GatedMLP(RMSNorm(h; eps); hidden)
}

layer Decoder(x: [N, T, D]; layers: int, heads: int, kv_heads: int, head_dim: int, hidden: int,
              eps: float, theta: float) -> (y: [N, T, D]) {
    """`layers` blocks with the same rotary angles and the final normalization."""
    positions = Expand(arange(T, step=1.0), [N, T])
    (cos_cache, sin_cache) = RotaryCache(positions; dim=head_dim, theta)
    for i in 0:layers {
        x = DecoderBlock(x, cos_cache, sin_cache; heads, kv_heads, head_dim, hidden, eps)
    }
    y = RMSNorm(x; eps)
}

layer ParallelBlock(x: [N, T, D], cos_cache: [N, T, R], sin_cache: [N, T, R]; heads: int,
                    hidden: int, eps: float) -> (y: [N, T, D]) {
    """
    Block of Phi-1, Phi-1.5 and Phi-2: attention and feed-forward network read the same layer
    normalization and are added in one sum. The first `2R` channels of every head are rotated;
    all projections have biases.
    """
    h = LayerNorm(x; eps)
    q = RotaryEmbedding(Linear(h; out=D), cos_cache, sin_cache; heads, dim=2R)
    k = RotaryEmbedding(Linear(h; out=D), cos_cache, sin_cache; heads, dim=2R)
    a = Linear(ScaledDotProductAttention(q, k, Linear(h; out=D); heads, causal=true); out=D)
    y = x + a + MLP(h; hidden, act=GELU(; approximate=:tanh))
}

model Phi(@dtype(:int64) ids: [N, T]; vocab: int = 100352, dim: int = 5120, layers: int = 40,
          heads: int = 40, kv_heads: int = 10, head_dim: int = 128, hidden: int = 17920,
          eps: float = 1e-5, theta: float = 250000.0) -> (logits: [N, T, vocab]) {
    """Phi-4 with 14.7B parameters. `logits[:, t]` scores the token after `ids[:, t]`."""
    param words: [vocab, dim]
    y = Decoder(Gather(words, ids); layers, heads, kv_heads, head_dim, hidden, eps, theta)
    logits = Linear(y; out=vocab, use_bias=false)
}

model PhiGenerate(@dtype(:int64) prompt: [N, P]; vocab: int = 100352, dim: int = 5120,
                  layers: int = 40, heads: int = 40, kv_heads: int = 10, head_dim: int = 128,
                  hidden: int = 17920, eps: float = 1e-5, theta: float = 250000.0,
                  max_new: int = 128, eos: int = 100265) -> (output: [N, P + max_new]) {
    """
    Continues every prompt with the most probable tokens until <|im_end|> or by `max_new` tokens.
    The prompts of a batch have the same length.
    """
    param words: [vocab, dim]
    let decoder = Decoder(; layers, heads, kv_heads, head_dim, hidden, eps, theta)
    let head = Linear(; out=vocab, use_bias=false)
    tokens = Concat(prompt, Expand(arange(eos + 1, start=eos), [N, max_new]); axis=1)
    ended = full([N], false)
    step = arange(P + 1, start=P)
    while !All(ended), max=max_new {
        # the causal decoder reads the whole text again instead of keeping its keys and values
        y = Gather(decoder(Gather(words, tokens)), step[0] - 1; axis=1)
        token = Where(ended, eos, ArgMax(head(y); axis=-1))
        tokens = Where(arange(P + max_new) .== step, Unsqueeze(token, axis=1), tokens)
        ended = ended .| (token .== eos)
        step = step + 1
    }
    output = tokens
}

model Phi2(@dtype(:int64) ids: [N, T]; vocab: int = 51200, dim: int = 2560, layers: int = 32,
           heads: int = 32, hidden: int = 10240, rotary: int = 32, eps: float = 1e-5)
    -> (logits: [N, T, vocab]) {
    """Phi-2; Phi-1 and Phi-1.5 are the same graph with 24 layers of width 2048."""
    param words: [vocab, dim]
    h = Gather(words, ids)
    (cos_cache, sin_cache) = RotaryCache(Expand(arange(T, step=1.0), [N, T]); dim=rotary)
    for i in 0:layers {
        h = ParallelBlock(h, cos_cache, sin_cache; heads, hidden, eps)
    }
    logits = Linear(LayerNorm(h; eps); out=vocab)
}
```

- **Fidelity:** faithful: Phi-4 with 14,659,507,200 parameters as in the released checkpoint, and as
  `Phi2` the parallel block, with 2,779,683,840 parameters for Phi-2 and 1,418,270,720 for Phi-1 and
  Phi-1.5 (`dim=2048`, `layers=24`, `hidden=8192`). `Phi` also covers Phi-3-mini and Phi-3-medium
  with `theta=10000.0` and their sizes, except for the attention window of the short versions. The
  generation reads the whole text again in every step instead of keeping keys and values, which
  gives the same result. Left out: sampling and the tokenizer.
- **Std ops:** `Linear`, `RotaryEmbedding`, `ScaledDotProductAttention`, `RMSNorm`, `GatedMLP`,
  `Expand`, `arange`, `RotaryCache`, `LayerNorm`, `MLP`, `GELU`, `Gather`, `Concat`, `full`, `All`,
  `Where`, `ArgMax`, `Unsqueeze`.
- **Local layers:** `Attention` (std `MultiHeadAttention` has no rotary positions), `DecoderBlock`,
  `Decoder`, `ParallelBlock`.
- **ONNX:** all models export with `sinnd-onnx` (701, 24 and 630 nodes; the generation is a `Loop`).
  The weights exceed the 2 GiB of a protobuf file: use `--external-data` or `--weights inputs`. With
  the released weights of Phi-1.5 the logits of the parallel model agree with `transformers` within
  4e-5 on values up to 25 for texts of up to 40 tokens. A small model with random weights in the
  form of Phi-4 agrees within 3e-5, and 16 generated texts are equal.

## References

- **Paper:** Suriya Gunasekar, Yi Zhang, Jyoti Aneja, Caio César Teodoro Mendes, Allie Del Giorno,
  et al., "Textbooks Are All You Need", 2023. <https://arxiv.org/abs/2306.11644>
- **Paper (Phi-4):** Marah Abdin, Jyoti Aneja, Harkirat Behl, Sébastien Bubeck, Ronen Eldan, et al.,
  "Phi-4 Technical Report", 2024. <https://arxiv.org/abs/2412.08905>
- **Code:** the training code is not published; model code with the weights at
  <https://huggingface.co/microsoft/phi-4>
- **Reference implementation:** `Phi3ForCausalLM` (Phi-3, Phi-4) and `PhiForCausalLM` (Phi-1 to
  Phi-2) in Hugging Face `transformers` with the released weights
  <https://huggingface.co/microsoft/phi-4> and <https://huggingface.co/microsoft/phi-1_5>
- **Further reading:** Yuanzhi Li et al., "Textbooks Are All You Need II: phi-1.5 technical report",
  2023 <https://arxiv.org/abs/2309.05463>; Marah Abdin et al., "Phi-3 Technical Report: A Highly
  Capable Language Model Locally on Your Phone", 2024 <https://arxiv.org/abs/2404.14219>;
  "Phi-4-Mini Technical Report: Compact yet Powerful Multimodal Language Models via
  Mixture-of-LoRAs", 2025 <https://arxiv.org/abs/2503.01743>
