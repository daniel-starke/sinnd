---
name: BLOOM
aliases: [BigScience Large Open-science Open-access Multilingual Language Model, BLOOMZ]
authors: [Teven Le Scao, Angela Fan, Christopher Akiki, Ellie Pavlick, Suzana Ilić, et al.]
organization: [BigScience]
published: 2022-07-12
venue: JMLR 2024
field: language
tags: [transformer, decoder-only, autoregressive, alibi, multilingual, pre-training, open-weights]
parameters:
  BLOOM-560M: 559M
  BLOOM-1.1B: 1.07B
  BLOOM-1.7B: 1.72B
  BLOOM-3B: 3.0B
  BLOOM-7.1B: 7.07B
  BLOOM: 176B
license: BigScience BLOOM RAIL 1.0
sinnd: faithful
---

# BLOOM

A decoder-only language model with 176 billion parameters, built in the open by the BigScience
collaboration of hundreds of researchers and trained on 46 natural and 13 programming languages. It
follows [GPT-3](gpt.md) but encodes positions with ALiBi, a penalty on the attention scores that
grows with the distance.

## Purpose and applications

Until 2022 the largest language models were built by few companies, mostly for English, and most
were not public. BigScience was a one-year project with over 1,200 registered participants that
planned the data, the model and the evaluation together and published them: the data set ROOTS, the
tools, the code and the weights in six sizes.

BLOOM generates text in its 59 languages from a prompt. BLOOMZ, the same model fine-tuned on many
tasks, follows instructions without examples, also in languages for which it saw no such tasks. The
small sizes are used in studies of multilingual models, and as a base for further languages.

## Key innovations

- **Open multilingual data**: ROOTS combines 498 data sets with 1.61 TB of text, chosen and
  documented for each language by speakers and researchers (§3.1).
- **Design choices by zero-shot tests**: a model of this size is used without fine-tuning, so
  variants with 1.3 and 6.7 billion parameters were compared on tasks without training on them.
  ALiBi did better than learned and rotary positions, even at the length used in training (§3.2).
- **Normalization of the embeddings**: an additional layer normalization directly after the token
  table made the training of a 104B test model stable (§3.2.2).

## Architecture

The network is that of GPT-2 and [GPT-3](gpt.md): in every block attention and then the feed-forward
network read the normalized residual stream, all layers have biases, and the token table is also the
output layer. There is no position table. Instead each head subtracts its own multiple of the
distance between query and key from the attention scores; for `n` heads the factors form the
geometric series `2^(-8i/n)`, `i = 1..n`, with an interpolation if `n` is no power of two. Reference
variant: BLOOM-560M with 24 blocks of width 1024 and 16 heads.

| Stage | Operation | Output shape |
|---|---|---|
| Input | token ids | `[N, T]` |
| Embedding | token table, layer normalization | `[N, T, 1024]` |
| Position bias | minus slope of the head times distance | `[16, T, T]` |
| Block x24 | normalization, causal attention with the bias, 16 heads of width 64, residual sum | `[N, T, 1024]` |
| | normalization, 1024 → 4096 → 1024 with GELU, residual sum | `[N, T, 1024]` |
| Output | normalization, product with the transposed token table | `[N, T, 250880]` |

The largest model has 70 blocks of width 14,336 with 112 heads.

## Features

- 46 natural languages and 13 programming languages with one vocabulary of 250,680 tokens and 200
  reserved ones. Merges start from bytes, so that no text gives unknown tokens.
- Trained on sequences of 2,048 tokens. ALiBi has no parameters and no maximum length.
- Weights under a license that is open but forbids certain harmful uses.
- Fine-tuned variants for instructions (BLOOMZ) and for text embeddings (SGPT-BLOOM).

## Compute and data

- **Training data:** ROOTS, about 341 billion tokens; the 176B model saw 366 billion, 25 billion of
  them a second time.
- **Training cost:** 3.5 months on 384 A100 GPUs with 80 GB, 1,082,990 GPU hours and 433 MWh. The
  electricity caused 25 tons of CO2, and about 81 tons with the production of the hardware and idle
  consumption.
- **Results:** WMT14 with one example: 34.2 BLEU English to French and 35.4 French to English. In
  the English tasks of HELM the accuracy is roughly that of the first GPT-3 davinci and below OPT.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| BLOOM-1.1B, -1.7B, -3B, -7.1B | 2022 | 24, 24, 30 and 30 blocks of width 1536, 2048, 2560 and 4096 | — |
| BLOOM (176B) | 2022 | 70 blocks of width 14,336, 112 heads | — |
| BLOOMZ | 2022 | Fine-tuned on xP3, tasks in 46 languages | — |
| SGPT-BLOOM | 2022 | Fine-tuned to produce text embeddings for search | — |
| Falcon-RW | 2023 | English models with ALiBi to test the data set RefinedWeb | [Falcon](falcon.md) |

## Lineage

- **Predecessors:** [GPT-3](gpt.md) (architecture), ALiBi (Press et al. 2021), Megatron-LM and
  DeepSpeed (code base), T0 (fine-tuning on many tasks for BLOOMZ).
- **Successors:** BLOOMZ; [OLMo](olmo.md) continues the open development. Later open models mostly
  prefer rotary positions, for example [LLaMA](llama.md) and [Falcon](falcon.md).

## Strengths and weaknesses

### Strengths

- Data, decisions, training logs and weights are documented and public.
- Good translation between its larger languages without fine-tuning.
- ALiBi needs neither parameters nor trigonometric functions and does not limit the length.

### Weaknesses

- On English tasks behind models of similar size that were trained mostly on English.
- By later findings on scaling, 366 billion tokens are few for 176 billion parameters.
- The large vocabulary makes up almost half of the smallest model (257M of 559M parameters).
- Every head has its own keys and values, so the cache for generation is large.

## SiNND

```sinnd
import std.nn

layer Attention(x: [N, T, D], bias: [heads, T, T]; heads: int) -> (y: [N, T, D]) {
    """Causal self-attention; ALiBi adds a penalty per head that grows with the distance."""
    a = ScaledDotProductAttention(Linear(x; out=D), Linear(x; out=D), Linear(x; out=D), bias; heads,
                                  causal=true)
    y = Linear(a; out=D)
}

layer DecoderBlock(x: [N, T, D], bias: [heads, T, T]; heads: int, hidden: int) -> (y: [N, T, D]) {
    """Attention, then the feed-forward network; each reads the normalized residual stream."""
    h = x + Attention(LayerNorm(x; eps=1e-5), bias; heads)
    y = h + MLP(LayerNorm(h; eps=1e-5); hidden, act=GELU(; approximate=:tanh))
}

layer Decoder(x: [N, T, D]; layers: int, heads: int, hidden: int) -> (y: [N, T, D]) {
    """
    Normalizes the embeddings (paper §3.2.3), then `layers` blocks and the final normalization.
    """
    h = LayerNorm(x; eps=1e-5)
    bias = AlibiBias(; heads, rows=T)()
    for i in 0:layers {
        h = DecoderBlock(h, bias; heads, hidden)
    }
    y = LayerNorm(h; eps=1e-5)
}

model BLOOM(@dtype(:int64) ids: [N, T]; vocab: int = 250880, dim: int = 1024, layers: int = 24,
            heads: int = 16, hidden: int = 4096) -> (logits: [N, T, vocab]) {
    """
    BLOOM-560M. `logits[:, t]` scores the token after `ids[:, t]`. The output layer is the token
    table.
    """
    param words: [vocab, dim]
    logits = Decoder(Gather(words, ids); layers, heads, hidden) * words'
}

model BLOOMGenerate(@dtype(:int64) prompt: [N, P]; vocab: int = 250880, dim: int = 1024,
                    layers: int = 24, heads: int = 16, hidden: int = 4096, max_new: int = 128,
                    eos: int = 2) -> (output: [N, P + max_new]) {
    """
    Continues every prompt with the most probable tokens until </s> or by `max_new` tokens. The
    prompts of a batch have the same length.
    """
    param words: [vocab, dim]
    let decoder = Decoder(; layers, heads, hidden)
    tokens = Concat(prompt, Expand(arange(eos + 1, start=eos), [N, max_new]); axis=1)
    ended = full([N], false)
    step = arange(P + 1, start=P)
    while !All(ended), max=max_new {
        # the causal decoder reads the whole text again instead of keeping its keys and values
        y = Gather(decoder(Gather(words, tokens)), step[0] - 1; axis=1)
        token = Where(ended, eos, ArgMax(y * words'; axis=-1))
        tokens = Where(arange(P + max_new) .== step, Unsqueeze(token, axis=1), tokens)
        ended = ended .| (token .== eos)
        step = step + 1
    }
    output = tokens
}
```

- **Fidelity:** faithful: BLOOM-560M with 559,214,592 parameters as in the released checkpoint. With
  the sizes of the other models the block has the parameter counts of the paper, 176,247,271,424 for
  the largest. BLOOM adds the slope times the position of the key instead of minus the slope times
  the distance; the two differ by a constant per row of scores, which the softmax removes. The GELU
  is the tanh form as in the released model. `BLOOMGenerate` reads the whole text again in every
  step instead of keeping keys and values, which gives the same result. Left out: sampling and the
  tokenizer.
- **Std ops:** `ScaledDotProductAttention`, `Linear`, `LayerNorm`, `MLP`, `GELU`, `AlibiBias`,
  `Gather`, `Concat`, `Expand`, `arange`, `full`, `All`, `Where`, `ArgMax`, `Unsqueeze`.
- **Local layers:** `Attention`, `DecoderBlock`, `Decoder`.
- **ONNX:** both models export with `sinnd-onnx` (458 and 24 nodes; the generation is a `Loop`); the
  weights exceed the 2 GiB of a protobuf file, so use `--external-data`. With the released weights
  the logits agree with `transformers` within 2e-3 on values up to 430 for texts of up to 40 tokens,
  and 16 continuations of 16 tokens are equal. *"La capitale de l'Allemagne est"* is continued with
  *"Berlin, la plus grande ville de la région."* Small models with 4 and 6 heads, the second not a
  power of two, agree within 5e-5.

## References

- **Paper:** BigScience Workshop: Teven Le Scao, Angela Fan, Christopher Akiki, Ellie Pavlick,
  Suzana Ilić, et al., "BLOOM: A 176B-Parameter Open-Access Multilingual Language Model", JMLR 2024.
  <https://arxiv.org/abs/2211.05100>
- **Code:** <https://github.com/bigscience-workshop/Megatron-DeepSpeed>
- **Reference implementation:** `BloomForCausalLM` in Hugging Face `transformers` with the released
  weights <https://huggingface.co/bigscience/bloom-560m> and
  <https://huggingface.co/bigscience/bloom>
- **Further reading:** Ofir Press, Noah A. Smith, Mike Lewis, "Train Short, Test Long: Attention
  with Linear Biases Enables Input Length Extrapolation", 2021 <https://arxiv.org/abs/2108.12409>;
  Teven Le Scao et al., "What Language Model to Train if You Have One Million GPU Hours?", 2022
  <https://arxiv.org/abs/2210.15424>; Niklas Muennighoff et al., "Crosslingual Generalization
  through Multitask Finetuning", 2022 <https://arxiv.org/abs/2211.01786>; Hugo Laurençon et al.,
  "The BigScience ROOTS Corpus: A 1.6TB Composite Multilingual Dataset", 2023
  <https://arxiv.org/abs/2303.03915>
