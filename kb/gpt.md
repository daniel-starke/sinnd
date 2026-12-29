---
name: GPT
aliases: [Generative Pre-trained Transformer, GPT-1, GPT-2, GPT-3]
authors: [Alec Radford, Karthik Narasimhan, Tim Salimans, Ilya Sutskever]
organization: [OpenAI]
published: 2018-06-11
field: language
tags: [transformer, decoder-only, self-attention, autoregressive, pre-training, fine-tuning, zero-shot, few-shot, in-context-learning, byte-level-bpe]
parameters:
  GPT-1: 117M
  GPT-2 Small: 124M
  GPT-2 Medium: 355M
  GPT-2 Large: 774M
  GPT-2 XL: 1.56B
  GPT-3: 175B
license: MIT
sinnd: faithful
---

# GPT

A [Transformer](transformer.md) decoder without encoder, trained to predict the next token of plain
text. Three papers show what this one objective is good for: GPT-1 is fine-tuned for each task,
GPT-2 performs tasks without any training on them, and GPT-3 learns them from a few examples in its
input. Most later language models are decoders of this kind.

## Purpose and applications

Labeled data is scarce for most language tasks, while plain text is abundant. GPT-1 therefore first
trains a language model on books and then fine-tunes the whole network for the task, with only a
linear layer on top. Earlier methods such as [ELMo](elmo.md) fed pre-trained features into a network
built for each task.

GPT-2 asks how far the language model gets without fine-tuning: a document followed by a question,
or by "TL;DR:", makes the model answer or summarize by continuing the text. GPT-3 is over a hundred
times larger and is given a description of the task and some solved examples as part of the input.
This way of using a model, by prompting it, is how language models are mostly used today.

## Key innovations

- **Generative pre-training of a Transformer**: a decoder is trained as a language model on
  unlabeled text and then fine-tuned as a whole; without the pre-training the average score of the
  tasks drops from 74.7 to 59.9 (GPT-1, Table 5).
- **Inputs instead of architectures**: pairs of sentences and multiple-choice questions are written
  as one sequence with delimiter tokens, so that the same network serves all tasks (GPT-1, §3.3).
- **Zero-shot tasks**: a language model that has read enough varied text performs tasks it was never
  trained for, and becomes better at them with its size (GPT-2).
- **In-context learning**: examples in the input take the place of training steps. The gain from
  examples grows with the size of the model (GPT-3, Figure 1.2).
- **Byte-level BPE**: merges start from bytes, so that every text can be encoded without unknown
  tokens (GPT-2, §2.2).

## Architecture

The network is a stack of equal blocks. A block adds the result of causal self-attention to its
input, then the result of a feed-forward network of four times the width with GELU. GPT-2 normalizes
the input of both functions, adds a last normalization after the stack, and scales the initial
weights of the residual layers by `1 / √N` for `N` residual layers. Token embeddings and learned
position embeddings are summed at the input, and the table of token embeddings also serves as output
layer. Reference variant: GPT-2 Small with 12 blocks, width 768 and 12 heads.

| Stage | Operation | Output shape |
|---|---|---|
| Input | token ids, up to 1,024 | `[N, T]` |
| Embedding | token table plus position table | `[N, T, 768]` |
| Block x12 | normalization, causal attention with 12 heads of width 64, residual sum | `[N, T, 768]` |
| | normalization, 768 → 3072 → 768 with GELU, residual sum | `[N, T, 768]` |
| Output | normalization, product with the transposed token table | `[N, T, 50257]` |
| Generation | draw from the 40 most probable tokens, append, repeat | `[N, P + length]` |

GPT-1 has the same size but normalizes the residual sums, as the original Transformer does, and has
no last normalization; it reads 512 tokens with a vocabulary of 40,478. GPT-3 has 96 blocks of width
12,288 with 96 heads and reads 2,048 tokens. Its layers alternate between dense attention and the
locally banded patterns of the [Sparse Transformer](sparse-transformer.md).

## Features

- One model for scoring and generating text; GPT-1 also has classifiers fine-tuned per task.
- Context of 512 (GPT-1), 1,024 (GPT-2) and 2,048 tokens (GPT-3). The learned position table does
  not allow longer inputs.
- Any Unicode text can be encoded with the 50,257 tokens of GPT-2.
- Keys and values of earlier tokens can be kept while generating, as the official code does.
- Weights are public for GPT-1 and all four sizes of GPT-2, not for GPT-3.

## Compute and data

- **Training data:** GPT-1: BooksCorpus, over 7,000 unpublished books. GPT-2: WebText, 8 million
  documents (40 GB) behind links that got at least 3 karma on Reddit, without Wikipedia. GPT-3: 300
  billion tokens, drawn to 60% from filtered Common Crawl, 22% from WebText2, 8% each from two book
  corpora and 3% from Wikipedia.
- **Training cost:** GPT-1: 100 epochs with batches of 64 sequences of 512 tokens. GPT-3: 3.14e23
  FLOPs or 3,640 petaflop/s-days on V100 GPUs. The papers give no training compute for GPT-1 and
  GPT-2.
- **Results:** GPT-1 set the state of the art on 9 of 12 data sets, for example 72.8 on GLUE
  (before: 68.9) and 86.5% on Story Cloze (77.6%). GPT-2 XL without fine-tuning: 63.24% on LAMBADA,
  55 F1 on CoQA, perplexity 18.34 on WikiText-2. GPT-3 with examples in the input: 86.4% on LAMBADA,
  71.2% on TriviaQA and 71.8 on SuperGLUE, where a fine-tuned [BERT](bert.md)-Large has 69.0 and the
  best system 89.0.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| GPT-1 | 2018 | Normalization after the residual sums, 512 positions, 40,478 tokens | — |
| GPT-2 Medium, Large, XL | 2019 | 24, 36 and 48 blocks of width 1,024, 1,280 and 1,600 | — |
| GPT-3 | 2020 | 96 blocks of width 12,288, 2,048 positions, every other layer with sparse attention | — |
| Sparse Transformer | 2019 | Attention patterns that skip most positions | [Sparse Transformer](sparse-transformer.md) |
| GPT-J, GPT-NeoX | 2021 | Rotary positions, attention and feed-forward network side by side | [GPT-NeoX](gpt-neox.md) |
| BLOOM | 2022 | ALiBi instead of learned positions, 46 languages | [BLOOM](bloom.md) |
| LLaMA | 2023 | RMSNorm, SwiGLU, rotary positions, no biases | [LLaMA](llama.md) |

## Lineage

- **Predecessors:** [Transformer](transformer.md) (architecture), [ELMo](elmo.md) (pre-trained
  language models as features), ULMFiT and its base [AWD-LSTM](awd-lstm.md) (fine-tuning of a
  pre-trained language model), [Sparse Transformer](sparse-transformer.md) (attention of GPT-3).
- **Successors:** [BERT](bert.md) (both directions), [GPT-NeoX](gpt-neox.md), [PaLM](palm.md),
  [BLOOM](bloom.md), [LLaMA](llama.md) and the other decoder-only language models, and the
  open-weight [gpt-oss](gpt-oss.md); [Decision Transformer](decision-transformer.md) for games and
  robots.

## Strengths and weaknesses

### Strengths

- Learns from any text and needs no labels.
- The same network handles every task that can be phrased as text to be continued.
- GPT-3 adapts to a new task from a few examples, without training.
- A simple, regular structure that was scaled from 117M to 175B parameters with few changes.

### Weaknesses

- A token never sees the text to its right, a disadvantage for understanding tasks that
  [BERT](bert.md) showed.
- The position table limits the length of the input.
- GPT-3 stays weak on some tasks even with examples, for example 49.4% on WiC, where two contexts of
  a word are compared.
- Training GPT-3 took several thousand petaflop/s-days, and its weights are not public.

## SiNND

```sinnd
import std.nn

layer DecoderBlock(x: [N, T, D]; heads: int, hidden: int) -> (y: [N, T, D]) {
    """
    One block of GPT-2: the layer normalizations stand before the attention and before the
    feed-forward network (GPT-2 §2.3), the GELU is the tanh form of the official code.
    """
    h = x + MultiHeadAttention(LayerNorm(x; eps=1e-5); heads, causal=true)
    y = h + MLP(LayerNorm(h; eps=1e-5); hidden, act=GELU(; approximate=:tanh))
}

layer Decoder(x: [N, T, D]; layers: int, heads: int, hidden: int, positions: int)
    -> (y: [N, T, D]) {
    """Learned positions, `layers` blocks and the final layer normalization."""
    param position: [positions, D]
    h = x .+ Gather(position, arange(T))
    for i in 0:layers {
        h = DecoderBlock(h; heads, hidden)
    }
    y = LayerNorm(h; eps=1e-5)
}

layer SampleTopK(logits: [N, V]; temperature: float, top_k: int) -> (token: [N]) {
    """Draws a token from the softmax over the `top_k` largest logits (`sample.py`)."""
    scores = logits / temperature
    (best, _) = TopK(scores; k=top_k)
    scores = Where(scores .< best[:, top_k - 1:top_k], -inf, scores)
    noise = -log(-log(random_uniform_like(scores, low=1.2e-38)))        # Gumbel noise
    token = ArgMax(scores + noise; axis=-1)
}

model GPT(@dtype(:int64) ids: [N, T]; vocab: int = 50257, dim: int = 768, layers: int = 12,
          heads: int = 12, hidden: int = 3072, positions: int = 1024) -> (logits: [N, T, vocab]) {
    """
    GPT-2 Small. `logits[:, t]` scores the token after `ids[:, t]`; the output layer is the
    transposed token table.
    """
    param words: [vocab, dim]
    logits = Decoder(Gather(words, ids); layers, heads, hidden, positions) * words'
}

model GPTGenerate(@dtype(:int64) prompt: [N, P]; vocab: int = 50257, dim: int = 768,
                  layers: int = 12, heads: int = 12, hidden: int = 3072, positions: int = 1024,
                  length: int = 128, temperature: float = 1.0, top_k: int = 40)
    -> (output: [N, P + length]) {
    """
    Continues every prompt by `length` sampled tokens. The official loop has no stop token either:
    texts are cut at <|endoftext|> afterwards.
    """
    param words: [vocab, dim]
    let decoder = Decoder(; layers, heads, hidden, positions)
    tokens = Concat(prompt, Expand(arange(1), [N, length]); axis=1)
    step = arange(P + 1, start=P)
    while step[0] .< P + length, max=length {
        # the causal decoder reads the whole text again instead of keeping its keys and values
        y = Gather(decoder(Gather(words, tokens)), step[0] - 1; axis=1)
        token = SampleTopK(y * words'; temperature, top_k)
        tokens = Where(arange(P + length) .== step, Unsqueeze(token, axis=1), tokens)
        step = step + 1
    }
    output = tokens
}
```

- **Fidelity:** faithful: GPT-2 Small as in the official code, 124,439,808 parameters as in the
  released checkpoint without its stored causal masks. The larger GPT-2 models set `dim`, `layers`,
  `heads` and `hidden`. `GPTGenerate` samples like the official `sample.py` with its `top_k` option;
  it reads the whole text again in every step instead of keeping keys and values, which gives the
  same result. Left out: dropout, the `top_p` option and the tokenizer.
- **Std ops:** `MultiHeadAttention`, `LayerNorm`, `MLP`, `GELU`, `Gather`, `arange`, `TopK`,
  `Where`, `log`, `random_uniform_like`, `ArgMax`, `Concat`, `Expand`, `Unsqueeze`.
- **Local layers:** `DecoderBlock`, `Decoder`, `SampleTopK`.
- **ONNX:** both models export with `sinnd-onnx` (230 and 23 nodes; the generation is a `Loop`).
  With the released weights the logits agree with `transformers` within 2e-4 on values down to -141
  for texts of up to 1,024 tokens. With equal random numbers, four texts of 20 sampled tokens are
  equal to those of a transcription of `sample.py`. onnxruntime 1.32 has no opset 22 kernel for the
  random numbers, so export the sampler with `--opset 21` to run it there.

## References

- **Paper:** Alec Radford, Karthik Narasimhan, Tim Salimans, Ilya Sutskever, "Improving Language
  Understanding by Generative Pre-Training", OpenAI, 2018.
  <https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf>
- **Paper (GPT-2):** Alec Radford, Jeffrey Wu, Rewon Child, David Luan, Dario Amodei, Ilya
  Sutskever, "Language Models are Unsupervised Multitask Learners", OpenAI, 2019.
  <https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf>
- **Paper (GPT-3):** Tom B. Brown, Benjamin Mann, Nick Ryder, Melanie Subbiah, Jared Kaplan, et al.,
  "Language Models are Few-Shot Learners", NeurIPS 2020. <https://arxiv.org/abs/2005.14165>
- **Code:** <https://github.com/openai/gpt-2>, GPT-1:
  <https://github.com/openai/finetune-transformer-lm>
- **Reference implementation:** `GPT2LMHeadModel` in Hugging Face `transformers` with the released
  weights <https://huggingface.co/openai-community/gpt2>
