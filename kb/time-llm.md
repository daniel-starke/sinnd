---
name: Time-LLM
authors: [Ming Jin, Shiyu Wang, Lintao Ma, Zhixuan Chu, James Y. Zhang, et al.]
organization: [Monash University, Ant Group, IBM Research, Griffith University, Alibaba Group, Hong Kong University of Science and Technology (Guangzhou)]
published: 2023-10-03
venue: ICLR 2024
field: time-series
fields: [language]
tags: [forecasting, multivariate, llm, llama, gpt-2, reprogramming, prompt, cross-attention, patches, frozen-backbone, channel-independence]
parameters:
  Time-LLM with Llama-7B (ETTh1, 96 steps ahead): 6.65B
  Time-LLM with GPT-2 (ETTh1, 96 steps ahead): 178M
  Trained part with Llama-7B: 45.4M
  Trained part with GPT-2: 53.4M
license: Apache-2.0
sinnd: faithful
---

# Time-LLM

Time-LLM forecasts with a language model that was trained on text only and is not changed. A small
trained part turns pieces of a series into mixtures of word vectors, a sentence with facts about the
series stands in front, and a linear layer reads the forecast from the last hidden states.

## Purpose and applications

There is far less data for series than for text. The authors want to use what a large language model
has learned about patterns, without the cost of training it. Writing the numbers as text, as LLMTime
does, splits them into odd tokens and is slow. Time-LLM instead feeds the model with vectors that
lie in the space of its words.

The paper tests long and short forecasts, training with 5% or 10% of the data, and use on a data set
other than the one of the training. The model became the usual example for language models in
forecasting, also for critics of the idea.

## Key innovations

- **Reprogramming**: 1,000 learned sums of all word vectors serve as *text prototypes*. By
  attention, each patch becomes a mixture of them. The input of the language model thus stays made
  of words.
- **Prompt as prefix**: a text in front names the data set, the task and facts of the series:
  smallest, largest and middle value, up or down, and the five lags at which it resembles itself.
  The model need not write numbers.
- **Frozen language model**: only the parts around it learn.

## Architecture

Reference variant: Llama-7B, ETTh1, 7 variables, 512 hours back, 96 hours ahead.

| Stage | Operation | Output shape |
|---|---|---|
| Input | scaled values; the prompt of each variable as tokens | `[N, 512, 7]`, `[N, 7, L]` |
| Scaling | mean 0 and deviation 1 for each window and variable | `[N, 512, 7]` |
| Patches | 64 pieces of 16 hours, 8 hours apart; convolution over three patches | `[N · 7, 64, 32]` |
| Prototypes | 1,000 sums over the vectors of all 32,000 words | `[1000, 4096]` |
| Reprogramming | attention of the patches to the prototypes, 8 heads of 128 | `[N · 7, 64, 4096]` |
| Language model, 32 blocks | prompt and patches in one row; weights fixed | `[N · 7, L + 64, 4096]` |
| Output | the first 128 features of the last 64 tokens in one row, linear layer, scaled back | `[N, 96, 7]` |

The prompt reads: "Dataset description: ... Task description: forecast the next 96 steps given the
previous 512 steps information; Input statistics: min value ..., max value ..., median value ...,
the trend of input is upward, top 5 lags are : ...".

Details of the code:

- **Lags**: the resemblance is computed on a circle, so a shift of 1 and one of 511 score the same,
  and shift 0 always scores best. The five lags thus hold only two other shifts.
- **Trend** is the last value minus the first one.
- **Filling up**: prompts of a batch have different lengths. The shorter ones are filled with end
  tokens behind the text, and nothing hides these. A forecast therefore depends a little on the
  other series of the batch.
- **More weights than in the paper**: the paper counts below 6.6 million trained weights. With the
  published settings and 1,000 prototypes the code has 45.4 million, 32 million of them for the
  prototypes.

## Features

- **Input:** any number of variables, each processed alone. Window and horizon are fixed.
- **Language models:** Llama-7B, GPT-2 and BERT in the code.
- **Prompt** as numbers in full length; a tokenizer is needed outside of the network.
  `TimeLLMStatistics` computes the numbers.
- **Checkpoints:** none; each data set and horizon needs its own training.
- **Memory:** the paper reports 32 GB for training with all 32 blocks and 11 GB with eight.

## Compute and data

- **Data and training:** the usual sets for long horizons and M4; Adam, rates from 1e-4 to 1e-2, up
  to 100 epochs, on A100 GPUs with 80 GB.
- **Long horizons, mean of four:** squared and absolute error ETTh1 0.408 and 0.423 (PatchTST 0.413
  and 0.430), ETTm1 0.329 (0.351), weather 0.225 (0.225), electricity 0.158 (0.161), traffic 0.388
  (0.390). For ETTh2 PatchTST is ahead (0.330 against 0.334).
- **M4:** SMAPE 11.98; N-HiTS 12.04, N-BEATS 12.25.
- **10% of the data:** ETTh1 0.556; GPT4TS 0.590, PatchTST 0.633.
- **Language models, ETTh1, 96 hours:** Llama 0.362, its first eight blocks 0.389, GPT-2 0.385, six
  blocks of GPT-2 0.394. Without prompt 0.398, without reprogramming 0.410.
- **Doubts:** Tan et al. removed the language model from Time-LLM and two similar models or replaced
  it by a small attention layer, and Time-LLM's forecasts became better in 35 of 40 cases.
- **Our run:** GPT-2 with 12 blocks, ETTh1, 96 hours: squared error 0.386 and absolute error 0.411
  on every fourth test window after five rounds (paper 0.385 and 0.419). Batches of 10 windows, a
  rate of 1e-3 halved after each round.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| GPT4TS (One Fits All) | 2023 | patches straight into GPT-2; its norms and positions are trained | — |
| LLMTime | 2023 | numbers as text, no training at all | — |
| Time-LLM with GPT-2 | 2023 | `body=:gpt2` in the block | — |
| Chronos | 2024 | architecture of a language model, but trained on series | [Chronos](chronos.md) |

## Lineage

- **Predecessors:** [LLaMA](llama.md) and [GPT-2](gpt.md) as body; [PatchTST](patchtst.md) for
  patches, separate variables and the output layer; [Autoformer](autoformer.md) for lags by the
  Fourier transform; reprogramming of a speech model for series (Voice2Series); RevIN for the
  scaling.
- **Compared with:** GPT4TS, LLMTime, [DLinear](dlinear.md), [PatchTST](patchtst.md),
  [TimesNet](timesnet.md), [FEDformer](fedformer.md), [Autoformer](autoformer.md),
  [Informer](informer.md), [Reformer](reformer.md), [N-BEATS and N-HiTS](n-beats.md).
- **Others:** [Lag-Llama](lag-llama.md), [TimesFM](timesfm.md) and [MOMENT](moment.md) are trained
  on series from the start.

## Strengths and weaknesses

### Strengths

- Uses an existing language model as it is; the trained part is small next to it.
- Good results with little training data.
- Facts about the data can be given as text.

### Weaknesses

- Very expensive for its accuracy: billions of weights for gains of about 1% over PatchTST with less
  than a million.
- It is disputed whether the language model helps at all.
- Must be trained for each data set and horizon.
- Tokenizing the numbers of each window and filling up the prompts make it awkward to run.

## SiNND

```sinnd
import std.nn

layer Patches(x: [M, T]; dim: int, patch: int, stride: int) -> (tokens: [M, (T - patch) ÷ stride + 2, dim]) {
    """
    Overlapping patches of a series that goes on with its last value for one more stride. The linear layer also reads the
    patches before and after; behind the last patch comes the first.
    """
    let P = (T - patch) ÷ stride + 2
    padded = Pad(x; pads=(0, 0, 0, stride), mode=:edge)
    cut = Gather(padded, Unsqueeze(stride * arange(P); axis=1) .+ arange(patch); axis=1)
    tokens = Conv(Pad(cut'; pads=(0, 0, 1, 0, 0, 1), mode=:wrap); out=dim, kernel=3, use_bias=false)'
}

layer Reprogram(x: [M, P, D], words: [V, E]; prototypes: int, heads: int, width: int) -> (y: [M, P, E]) {
    """
    Expresses each patch as a mixture of text prototypes (equation 1). A prototype is a learned sum of the vectors of all
    words of the language model.
    """
    source = Linear(words'; out=prototypes)'
    q = Linear(x; out=heads * width)
    k = Expand(Linear(source; out=heads * width), [M, prototypes, heads * width])
    v = Expand(Linear(source; out=heads * width), [M, prototypes, heads * width])
    y = Linear(ScaledDotProductAttention(q, k, v; heads); out=E)
}

layer Llama(x: [M, T, D]; layers: int, heads: int, hidden: int) -> (y: [M, T, D]) {
    """The body of Llama. Its weights stay as they are."""
    (cos_cache, sin_cache) = RotaryCache(Expand(arange(T, step=1.0), [M, T]); dim=D / heads)
    for i in 0:layers {
        h = RMSNorm(x; eps=1e-6)
        q = RotaryEmbedding(Linear(h; out=D, use_bias=false), cos_cache, sin_cache; heads)
        k = RotaryEmbedding(Linear(h; out=D, use_bias=false), cos_cache, sin_cache; heads)
        v = Linear(h; out=D, use_bias=false)
        x = x + Linear(ScaledDotProductAttention(q, k, v; heads, causal=true); out=D, use_bias=false)
        x = x + GatedMLP(RMSNorm(x; eps=1e-6); hidden)
    }
    y = RMSNorm(x; eps=1e-6)
}

layer GPT2(x: [M, T, D]; layers: int, heads: int, longest: int = 1024) -> (y: [M, T, D]) {
    """The body of GPT-2."""
    param positions: [longest, D]
    x = x .+ positions[0:T]
    for i in 0:layers {
        (q, k, v) = Split(Linear(LayerNorm(x; eps=1e-5); out=3D), (D, D, D), axis=2)
        x = x + Linear(ScaledDotProductAttention(q, k, v; heads, causal=true); out=D)
        x = x + MLP(LayerNorm(x; eps=1e-5); hidden=4D, act=GELU(; approximate=:tanh))
    }
    y = LayerNorm(x; eps=1e-5)
}

model TimeLLM(past: [N, T, C], @dtype(:int64) prompt: [N, C, L];
              T: int = 512, C: int = 7, H: int = 96, patch: int = 16, stride: int = 8, dim: int = 32, prototypes: int = 1000, heads: int = 8,
              width: int = 128, body: enum(:llama, :gpt2) = :llama, vocab: int = 32000, size: int = 4096, layers: int = 32,
              body_heads: int = 32, hidden: int = 11008)
    -> (forecast: [N, H, C]) {
    """
    Time-LLM with Llama-7B for the transformer data ETTh1. Each series becomes 64 tokens behind the tokens of its prompt, a
    text about the data, the task and the series. Trained are only the patches, the reprogramming and the last layer. With
    GPT-2: `body=:gpt2`, `vocab=50257`, `size=768`, `layers=12` and `body_heads=12`.
    """
    param words: [vocab, size]
    (scaled, mean, deviation) = SeriesNorm(past; axis=1)
    tokens = Patches(Rearrange(scaled, [N, T, C], [(N, C), T]); dim, patch, stride)
    text = Gather(words, Reshape(prompt, [N * C, L]))
    x = Concat(text, Reprogram(tokens, words; prototypes, heads, width), axis=1)
    if body == :llama {
        h = Llama(x; layers, heads=body_heads, hidden)
    } else {
        h = GPT2(x; layers, heads=body_heads)
    }
    let P = (T - patch) ÷ stride + 2
    last = Rearrange(h[:, -P:end, 0:width], [(N, C), P, width], [N, C, (width, P)])
    forecast = Linear(last; out=H)' .* deviation .+ mean
}

model TimeLLMStatistics(past: [N, T, C]; T: int = 512, C: int = 7, count: int = 5)
    -> (least: [N, C], largest: [N, C], median: [N, C], rise: [N, C], lags: [N, C, count]) {
    """
    The numbers for the prompt, of the scaled series: "min value ..., max value ..., median value ..., the trend of input is
    upward" (`rise` above 0) "..., top 5 lags are ...". A lag is a shift for which the series resembles itself.
    """
    (scaled, _, _) = SeriesNorm(past; axis=1)
    x = scaled'
    (sorted, _) = TopK(x; k=T, largest=false)
    least = sorted[:, :, 0]
    largest = sorted[:, :, T - 1]
    median = sorted[:, :, (T - 1) ÷ 2]
    rise = x[:, :, T - 1] - x[:, :, 0]
    (real, imaginary) = RFFT(x)
    power = real.^2 + imaginary.^2
    (_, lags) = TopK(IRFFT(power, zeros_like(power); length=T); k=count)
}
```

- **Fidelity:** faithful to the authors' PyTorch code. With random weights and small sizes both
  bodies agree within 3e-6 with a transcription around the models of `transformers`. No trained
  weights were released, so we trained the version with GPT-2 on ETTh1 with its released weights as
  body. The export agrees with the transcription within 3e-6 and has 0.394 and 0.409 on 59 windows,
  one every two days; the day before repeated has 0.530 and 0.439.
- **Llama-7B** was checked with random weights and small sizes only.
- **Outside of the block:** the tokenizer. `TimeLLMStatistics` agrees with the code for all numbers;
  for the lags the order within a pair of equal ones may differ.
- **Left out:** BERT as body, training, dropout.
- **Std ops:** `Pad`, `Gather`, `Unsqueeze`, `arange`, `Conv`, `Linear`, `Expand`,
  `ScaledDotProductAttention`, `RotaryCache`, `RMSNorm`, `RotaryEmbedding`, `GatedMLP`, `Split`,
  `LayerNorm`, `MLP`, `GELU`, `SeriesNorm`, `Rearrange`, `Reshape`, `Concat`, `TopK`, `RFFT`,
  `IRFFT`, `zeros_like`.
- **Local layers:** `Patches`, `Reprogram`, `Llama` and `GPT2`.
- **ONNX:** exports with `sinnd-onnx`: `TimeLLM` 633 nodes and 6,652,755,528 parameters,
  `TimeLLMStatistics` 65 nodes without parameters. With GPT-2 the model has 177,881,776 parameters.

## References

- **Paper:** Ming Jin, Shiyu Wang, Lintao Ma, Zhixuan Chu, James Y. Zhang, et al., "Time-LLM: Time
  Series Forecasting by Reprogramming Large Language Models", ICLR 2024,
  <https://arxiv.org/abs/2310.01728>
- **Code:** <https://github.com/KimMeen/Time-LLM>
- **Reference implementation:** `transformers`, `LlamaModel` and `GPT2Model`,
  <https://github.com/huggingface/transformers>
- **GPT4TS:** Tian Zhou, Peisong Niu, Xue Wang, Liang Sun, Rong Jin, "One Fits All: Power General
  Time Series Analysis by Pretrained LM", NeurIPS 2023, <https://arxiv.org/abs/2302.11939>
- **LLMTime:** Nate Gruver, Marc Finzi, Shikai Qiu, Andrew Gordon Wilson, "Large Language Models Are
  Zero-Shot Time Series Forecasters", NeurIPS 2023, <https://arxiv.org/abs/2310.07820>
- **Doubts:** Mingtian Tan, Mike A. Merrill, Vinayak Gupta, Tim Althoff, Thomas Hartvigsen, "Are
  Language Models Actually Useful for Time Series Forecasting?", NeurIPS 2024,
  <https://arxiv.org/abs/2406.16964>
