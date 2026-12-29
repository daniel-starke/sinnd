---
name: Moshi
aliases: [Mimi, Helium]
authors: [Alexandre Défossez, Laurent Mazaré, Manu Orsini, Amélie Royer, Patrick Pérez, et al.]
organization: [Kyutai]
published: 2024-09-17
field: speech
fields: [language, multimodal, audio]
tags: [speech-to-speech, dialogue, full-duplex, transformer, language-model, audio-codec, residual-vector-quantization, streaming, rope, audio-tokens]
parameters:
  Moshi 7B: 7.69B
  Mimi (codec, 8 codebooks): 83.5M
license: MIT and Apache 2.0 (code), CC-BY 4.0 (weights)
sinnd: faithful
---

# Moshi

Moshi is a model for spoken dialogue that listens and speaks at the same time. Every 80 ms, a
language model with 7.7B parameters reads the newest sound of the user as tokens and writes one text
token and the tokens of its own speech; the codec Mimi, a part of the work, makes tokens from sound
and back. Its theoretical latency is 160 ms, about 200 ms in practice, and it needs no rules for
whose turn it is.

## Purpose and applications

Voice assistants usually chain speech recognition, a language model and speech synthesis. The delays
of the parts add up to seconds, tone and emotion get lost in the text between them, and the system
has to decide when somebody has finished, although a part of natural speech overlaps (§1). Moshi
treats a conversation as two parallel streams of sound, one per speaker, and continues its own
stream while it receives the other one.

With other delays between text and sound, the same network transcribes or reads aloud while it runs
(§5.7). Kyutai built its later models for transcription, synthesis and simultaneous translation
(Hibiki) on the same architecture.

## Key innovations

- **Two streams** (§3.4.3): the tokens of both speakers are read in every step. Silence and
  interruptions are part of the data, so there are no turns.
- **Inner monologue** (§3.4.4): Moshi writes the text of its own speech, aligned to the words,
  before the sound of the same frame. This nearly triples the right answers to spoken questions
  (26.6% instead of 9.2% on Web Questions, Table 8).
- **Mimi, a streaming codec with meaning in the first codebook** (§3.3): the first codebook is
  trained to follow features of the speech model WavLM; the other seven, a residual quantizer beside
  it, care for the sound (*split RVQ*). With 12.5 frames per second it needs few steps of the
  language model.
- **Training without a reconstruction loss** (§3.3.1): Mimi learns from discriminators and their
  features alone. Its spectrograms fit less, but listeners rate it 81.0 instead of 58.8 (Table 4).
- **A small Transformer over the tokens of a frame** (§3.4.1): as in the RQ-Transformer, a large
  model runs once per frame and a small one writes its tokens one after the other; here every place
  has weights of its own.

## Architecture

Reference variant: Moshi 7B (Moshiko). `F` is the number of frames, 12.5 per second.

| Stage | Operation | Output shape |
|---|---|---|
| User | sound at 24 kHz | `[N, 1, 1920 F]` |
| Mimi encoder | convolutions with stride 4, 5, 6, 8, Transformer with 8 layers, convolution with stride 2 | `[N, 512, F]` |
| Quantizer | 1 semantic and 7 acoustic codebooks with 2,048 vectors of 256 numbers | `[N, 8, F]` |
| Tokens | text of Moshi, 8 codebooks of Moshi, 8 of the user | `[N, 17, F]` |
| Temporal transformer | sum of 17 embeddings, 32 layers | `[N, F, 4096]` |
| Text | linear layer | `[N, F, 32000]` |
| Depth transformer | 8 steps, 6 layers of width 1,024 | `[N, F, 8, 2048]` |
| Mimi decoder | mirror image of the encoder | `[N, 1, 1920 F]` |

**Mimi** is a causal [EnCodec](encodec.md) without LSTM. Transformers with width 512, 8 heads and
rotary positions stand before and behind the quantizer; they look back 250 steps of 40 ms, 10
seconds. (One place of the paper says 20 seconds.) Two linear layers project the encoder output to
256 channels, one for the semantic codebook and one for the residual quantizer; both results are
projected back and added.

The **temporal transformer** is Helium, a language model for text that was trained first: 32
pre-norm layers with RMSNorm, 32 heads, rotary positions and gated feed-forward networks with 11,264
channels. It looks back 3,000 frames, four minutes. The seven acoustic codebooks of both speakers
are delayed by one frame against the semantic ones and the text, so the model hears a frame
completely one step later.

The **depth transformer** starts with the text token, then writes the eight tokens of Moshi. Its
input is a projection of the temporal state plus the embedding of the token before. Attention
projections and feed-forward networks differ between the eight places, the norms do not. (Table 1 of
the paper gives the feed-forward network 4,096 channels, the released weights have two times 2,816
with a gate.)

In **use**, the text token is drawn with temperature 0.7 from the best 25, the sound tokens with 0.8
from the best 250. Text token 3 is a pause, and 0 announces the next word; about 65% of the tokens
in English conversations are such padding.

## Features

- **Input and output:** sound at 24 kHz in both directions, and the text of what Moshi says.
- **Latency:** 80 ms for a frame and 80 ms for the delay of the acoustic tokens; 200 ms on an L4
  GPU.
- **Length:** conversations of up to five minutes were trained.
- **Mimi:** 1.1 kbps with 8 codebooks; the released file has 32 for a higher quality. It works frame
  by frame and serves as a codec by itself.
- **Weights:** Moshiko (male voice) and Moshika (female voice), both synthetic, for PyTorch, MLX and
  Rust, also with 8 bits, for MLX also with 4 bits.

## Compute and data

- **Text model:** Helium was trained on 2.1T tokens, 12.5% from Wikipedia, StackExchange, scientific
  articles and similar sources, the rest from CommonCrawl; 500,000 steps with 4.2M tokens. It
  reaches 54.3% on MMLU, Llama 2 with 7B 45.3% (Table 2).
- **Sound:** 7 million hours, mostly English speech, transcribed by [Whisper](whisper.md) (1M steps,
  half of them on text only); the same data split into speakers (100,000 steps); 2,000 hours of
  telephone calls from the Fisher corpus (10,000 steps); and more than 20,000 hours of synthetic
  dialogues with one voice for Moshi (30,000 steps), on H100 GPUs (§4).
- **Mimi (Table 4, MUSHRA):** 81.0 at 1.1 kbps, SpeechTokenizer 74.3 at 4 kbps, SemantiCodec 64.8 at
  1.3 kbps, RVQGAN 31.3 at 1.5 kbps, recordings 90.6. It was trained for 4M steps on pieces of 12
  seconds.
- **Spoken questions (Table 8):**

| Model | Web Questions | LLaMA Questions | Trivia QA |
|---|:--:|:--:|:--:|
| Spectron (1B) | 6.1% | 22.9% | — |
| SpeechGPT (7B) | 6.5% | 21.6% | 14.8% |
| Moshi without inner monologue | 9.2% | 21.0% | 7.3% |
| Moshi | 26.6% | 62.3% | 22.8% |
| Helium, questions as text | 32.3% | 75.0% | 56.4% |

- **Knowledge after the training on sound:** 49.7% on MMLU, 4.6 points less than Helium.
- **Generated dialogues (Table 9):** at temperature 0.8 the perplexity of the transcripts is 41.9,
  for real conversations 59.6.
- **As synthesizer and recognizer (§5.7):** 4.7% WER for speech from text on LibriSpeech test-clean
  ([VALL-E](vall-e.md): 5.9%) and 5.7% for transcription, each with 2 seconds of delay.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Helium | 2024 | the text model by itself, with a context of 4,096 tokens | — |
| Mimi | 2024 | the codec by itself | — |
| Moshiko, Moshika | 2024 | the same network with another voice | — |
| Moshi with delayed streams | 2024 | text 2 seconds before the sound: synthesis; sound 2 seconds before the text: transcription | — |
| Hibiki | 2025 | simultaneous translation of speech with the same kind of network | — |

## Lineage

- **Predecessors:** [EnCodec](encodec.md) and SoundStream (codec), [HuBERT](hubert.md) and WavLM
  (features of speech), AudioLM (semantic before acoustic tokens), SpeechTokenizer (meaning in the
  first codebook), RQ-Transformer and [MEGABYTE](megabyte.md) (a small model below a large one),
  [MusicGen](musicgen.md) (delays between codebooks), dGSLM (dialogue in two streams).
- **Successors:** Hibiki and the models of Kyutai for transcription and synthesis.

## Strengths and weaknesses

### Strengths

- Answers after about 200 ms and can be interrupted, as it always listens.
- Keeps the knowledge of a text model: about three times as many right answers as without text.
- A codec with 1.1 kbps that sounds better than SpeechTokenizer with 4 kbps, and works while the
  sound comes in.
- One recipe for dialogue, synthesis and transcription.

### Weaknesses

- Knows less than its text model: 22.8% against 56.4% on Trivia QA.
- Conversations of a few minutes, in English and with one voice.
- Needs a GPU with 24 GB in PyTorch. With 4 bits per weight the MMLU falls by 5 to 10 points (Table
  11), 8 bits cost 2.
- Speech recognition with 2 seconds of delay is behind a streaming
  [Fast Conformer](fast-conformer.md) (5.7% against 3.6% WER).

## SiNND

```sinnd
import std.nn

layer CausalConv(x: [N, C, T]; out: int, kernel: int, stride: int = 1) -> (y: [N, out, T ÷ stride]) {
    """Convolution with zeros before the first step."""
    y = Conv(x; out, kernel, stride, pad=(kernel - stride, 0))
}

layer CausalUpsample(x: [N, C, T]; out: int, stride: int, groups: int = 1, use_bias: bool = true)
    -> (y: [N, out, stride * T]) {
    """Transposed convolution, cut at the end."""
    y = ConvTranspose(x; out, kernel=2 * stride, stride, groups, use_bias)[:, :, 0:stride * T]
}

layer ResidualUnit(x: [N, C, T]) -> (y: [N, C, T]) {
    """Two convolutions through half the channels, added to the input (SEANet)."""
    h = CausalConv(ELU(x), out=C ÷ 2, kernel=3)
    y = x + CausalConv(ELU(h), out=C, kernel=1)
}

layer CausalAttention(x: [N, T, D]; heads: int, context: int) -> (y: [N, T, D]) {
    """Attention with rotary positions to the last `context` steps, without biases."""
    (q, k, v) = Split(Linear(x, out=3D, use_bias=false), (D, D, D), axis=2)
    (c, s) = RotaryCache(Expand(arange(T, step=1.0), [N, T]), dim=D / heads)
    q = RotaryEmbedding(q, c, s; heads, interleaved=true)
    k = RotaryEmbedding(k, c, s; heads, interleaved=true)
    y = ScaledDotProductAttention(q, k, v; heads, causal=true, window=context)
    y = Linear(y, out=D, use_bias=false)
}

layer Bottleneck(x: [N, D, T]; layers: int, heads: int, context: int) -> (y: [N, D, T]) {
    """Transformer next to the quantizer, whose branches have a learned scale per channel."""
    h = x'
    for i in 0:layers {
        h = h + ChannelScale(CausalAttention(LayerNorm(h); heads, context))
        f = GELU(Linear(LayerNorm(h), out=4D, use_bias=false))
        h = h + ChannelScale(Linear(f, out=D, use_bias=false))
    }
    y = h'
}

layer ChannelScale(x: [N, T, D]) -> (y: [N, T, D]) {
    """LayerScale."""
    param scale: [D]
    y = x .* scale
}

layer MimiEncoder(wave: [N, 1, W], tables: [Q, E, B]; width: int, dim: int, strides: (int...),
                  layers: int, heads: int, context: int)
    -> (codes: [N, Q, cdiv(W, 2 * prod(strides))]) {
    """
    Sound to indices: SEANet encoder, Transformer and a convolution that halves the steps. The
    first codebook quantizes one projection of the result, the others the residuals of a second
    one (split residual vector quantization).
    """
    h = Pad(wave, pads=(0, 0, 0, 0, 0, -W % (2 * prod(strides))))
    h = CausalConv(h, out=width, kernel=7)
    for i in 0:len(strides) {
        let stride = strides[i]
        h = ELU(ResidualUnit(h))
        h = CausalConv(h, out=width * 2^(i + 1), kernel=2 * stride; stride)
    }
    h = Bottleneck(CausalConv(ELU(h), out=dim, kernel=3); layers, heads, context)
    h = Conv(Pad(h, pads=(0, 0, 2, 0, 0, 0), mode=:edge), out=dim, kernel=4, stride=2,
             use_bias=false)'
    semantic = Linear(h, out=B, use_bias=false)
    acoustic = Linear(h, out=B, use_bias=false)
    indices = for k in 0:Q {
        rest = semantic
        if k > 0 {
            rest = acoustic
        }
        table = tables[k]
        distance = Sum(table .* table, axes=(1,)) .- 2.0 * (rest * table')
        index = ArgMin(distance, axis=2)
        if k > 0 {
            acoustic = acoustic - Gather(table, index)
        }
        yield index
    }
    codes = Stack(indices..., axis=1)
}

layer MimiDecoder(@dtype(:int64) codes: [N, Q, F], tables: [Q, E, B]; width: int, dim: int,
                  strides: (int...), layers: int, heads: int, context: int)
    -> (wave: [N, 1, 2 * prod(strides) * F]) {
    """Indices to sound: the encoder in reverse with transposed convolutions."""
    acoustic = zeros([N, F, B])
    for k in 1:Q {
        acoustic = acoustic + Gather(tables[k], codes[:, k])
    }
    semantic = Linear(Gather(tables[0], codes[:, 0]), out=dim, use_bias=false)
    h = (semantic + Linear(acoustic, out=dim, use_bias=false))'
    h = CausalUpsample(h, out=dim, stride=2, groups=dim, use_bias=false)
    h = CausalConv(Bottleneck(h; layers, heads, context), out=width * 2^len(strides), kernel=7)
    for i in 0:len(strides) {
        let k = len(strides) - 1 - i
        h = ResidualUnit(CausalUpsample(ELU(h), out=width * 2^k, stride=strides[k]))
    }
    wave = CausalConv(ELU(h), out=1, kernel=3)
}

layer TokenEmbedding(@dtype(:int64) tokens: [S...]; num: int, dim: int) -> (y: [S..., dim]) {
    """A vector per token, zeros for the token -1 (nothing)."""
    present = Unsqueeze(Where(tokens .< 0, 0.0, 1.0), axis=-1)
    y = Embedding(max(tokens, 0); num, dim) .* present
}

layer TemporalTransformer(@dtype(:int64) tokens: [N, K, S]; streams: int, words: int, entries: int,
                          dim: int, layers: int, heads: int, hidden: int, context: int)
    -> (z: [N, S, dim], scores: [N, S, words]) {
    """
    Helium, the text model, over the sums of all tokens of a step: one of the text and one of
    each audio stream. `scores` are those of the text token of the step.
    """
    x = TokenEmbedding(tokens[:, 0]; num=words + 1, dim)
    for k in 1:streams {
        x = x + TokenEmbedding(tokens[:, k]; num=entries + 1, dim)
    }
    for i in 0:layers {
        x = x + CausalAttention(RMSNorm(x, eps=1e-8); heads, context)
        x = x + GatedMLP(RMSNorm(x, eps=1e-8); hidden)
    }
    z = RMSNorm(x, eps=1e-8)
    scores = Linear(z, out=words, use_bias=false)
}

layer DepthAttention(x: [M, D], memory: [M, K, R]; heads: int) -> (y: [M, D], next) {
    """Attention of one token of a step to itself and the tokens before it, kept in `memory`."""
    (q, kv) = Split(Linear(x, out=3D, use_bias=false), (D, 2D), axis=1)
    next = Concat(memory, Unsqueeze(kv, axis=1), axis=1)
    y = ScaledDotProductAttention(Unsqueeze(q, axis=1), next[:, :, 0:D], next[:, :, D:end]; heads)
    y = Linear(y[:, 0], out=D, use_bias=false)
}

layer Draw(scores: [M, V]; temperature: float, top_k: int) -> (token: [M]) {
    """Draws one of the `top_k` most probable tokens."""
    (best, indices) = TopK(scores / temperature, k=top_k)
    noise = -log(-log(random_uniform_like(best, low=1.2e-38)))          # Gumbel noise
    token = GatherElements(indices, ArgMax(best + noise, axis=1, keepdims=true), axis=1)[:, 0]
}

layer DepthTransformer(z: [M, Z], @dtype(:int64) text: [M], @dtype(:int64) audio: [M, books] = nothing;
                       books: int, words: int, entries: int, dim: int, layers: int, heads: int,
                       hidden: int, temperature: float = 1.0, top_k: int = 1)
    -> (tokens: [M, books], scores: [M, books, entries]) {
    """
    The audio tokens of one step, one after the other, from the state `z` of the temporal
    transformer. Every token has weights of its own except for the norms. Without the true
    tokens `audio`, it draws them.
    """
    let norms = for i in 0:2 * layers {
        yield RMSNorm(; eps=1e-8)
    }
    memories = for i in 0:layers {
        yield zeros([M, 0, 2 * dim])
    }
    last = text
    (tokens, scores) = for k in 0:books {
        x = Linear(z, out=dim, use_bias=false)
        x = x + TokenEmbedding(last; num=ifelse(k == 0, words, entries) + 1, dim)
        memories = for i in 0:layers {
            (h, memory) = DepthAttention(norms[2i](x), memories[i]; heads)
            x = x + h
            x = x + GatedMLP(norms[2i + 1](x); hidden)
            yield memory
        }
        score = Linear(x, out=entries, use_bias=false)
        if isnothing(audio) {
            last = Draw(score; temperature, top_k)
        } else {
            last = audio[:, k]
        }
        yield (last, score)
    }
    tokens = Stack(tokens..., axis=1)
    scores = Stack(scores..., axis=1)
}

layer Delay(@dtype(:int64) tokens: [N, K, T]; books: int, first: int, steps: int) -> (y) {
    """
    Tokens of a speaker shifted by `steps`, the acoustic ones by one step more; `first` stands
    before them.
    """
    semantic = Pad(tokens[:, 0:1, 0:T - steps], pads=(0, 0, steps, 0, 0, 0), value=first)
    acoustic = Pad(tokens[:, 1:books, 0:T - steps - 1], pads=(0, 0, steps + 1, 0, 0, 0), value=first)
    y = Concat(semantic, acoustic, axis=1)
}

model Mimi(wave: [N, 1, W]; books: int = 8, entries: int = 2048, code_dim: int = 256,
           width: int = 64, dim: int = 512, strides: (int...) = (4, 5, 6, 8), layers: int = 8,
           heads: int = 8, context: int = 250)
    -> (y: [N, 1, W], codes: [N, books, cdiv(W, 1920)]) {
    """
    The codec: 12.5 frames per second of sound at 24 kHz with one semantic and seven acoustic
    indices of 11 bits, 1.1 kbps.

    Args:
        books: codebooks in use; the released file has 32.
        context: steps of 40 ms that the Transformers look back, 10 seconds.
    """
    param tables: [books, entries, code_dim]
    codes = MimiEncoder(wave, tables; width, dim, strides, layers, heads, context)
    y = MimiDecoder(codes, tables; width, dim, strides, layers, heads, context)[:, :, 0:W]
}

model Moshi(@dtype(:int64) text: [N, T], @dtype(:int64) moshi: [N, books, T],
            @dtype(:int64) user: [N, books, T]; books: int = 8, words: int = 32000,
            entries: int = 2048, dim: int = 4096, layers: int = 32, heads: int = 32,
            hidden: int = 11264, context: int = 3000, depth_dim: int = 1024, depth_layers: int = 6,
            depth_heads: int = 16, depth_hidden: int = 2816)
    -> (text_logits: [N, T, words], audio_logits: [N, books, T - 1, entries]) {
    """
    The model as it is trained, on the text and the Mimi indices of Moshi and on those of the
    other speaker. `text_logits[:, t]` and `audio_logits[:, :, t]` score the tokens of frame `t`;
    the acoustic ones of the last frame would come one step later. The token -1 is no input.
    """
    before = Concat(Unsqueeze(Pad(text[:, 0:T - 1], pads=(0, 1, 0, 0), value=words), axis=1),
                    Delay(moshi; books, first=entries, steps=1),
                    Delay(user; books, first=entries, steps=1), axis=1)
    (z, text_logits) = TemporalTransformer(before; streams=2 * books + 1, words, entries, dim,
                                           layers, heads, hidden, context)
    now = Rearrange(Delay(moshi; books, first=entries, steps=0), [N, K, T], [(N, T), K])
    scores = DepthTransformer(Rearrange(z, [N, T, Z], [(N, T), Z]), Reshape(text, [N * T]), now;
                              books, words, entries, dim=depth_dim, layers=depth_layers,
                              heads=depth_heads, hidden=depth_hidden).scores
    scores = Rearrange(scores, [(N, T), K, V], [N, K, T, V])
    audio_logits = Concat(scores[:, 0:1, 0:T - 1], scores[:, 1:books, 1:T], axis=1)
}

model MoshiDialogue(wave: [N, 1, W]; books: int = 8, words: int = 32000, entries: int = 2048,
                    dim: int = 4096, layers: int = 32, heads: int = 32, hidden: int = 11264,
                    context: int = 3000, depth_dim: int = 1024, depth_layers: int = 6,
                    depth_heads: int = 16, depth_hidden: int = 2816, code_dim: int = 256,
                    text_temperature: float = 0.7, text_top_k: int = 25, temperature: float = 0.8,
                    top_k: int = 250)
    -> (speech: [N, 1, _], text: [N, _]) {
    """
    What Moshi says while it hears the sound `wave` (24 kHz) of the user: speech of the same
    length and one text token per frame of 80 ms, where 3 is a pause and 0 the end of one. In
    every step the temporal transformer reads the tokens of both speakers, then the text token
    and the eight audio tokens of Moshi are drawn.
    """
    param tables: [books, entries, code_dim]
    let temporal = TemporalTransformer(; streams=2 * books + 1, words, entries, dim, layers, heads,
                                       hidden, context)
    let depth = DepthTransformer(; books, words, entries, dim=depth_dim, layers=depth_layers,
                                 heads=depth_heads, hidden=depth_hidden, temperature, top_k)
    heard = MimiEncoder(wave, tables; width=64, dim=512, strides=(4, 5, 6, 8), layers=8, heads=8,
                        context=250)
    let F = size(heard, 2)
    # what the temporal transformer reads in the steps 0 to F
    user = Delay(Pad(heard, pads=(0, 0, 0, 0, 0, 1)); books, first=entries, steps=1)
    own = Concat(zeros_like(user[:, 0:1]) + words, zeros_like(user) + entries, axis=1)
    place = arange(F + 1)
    (words_said, drawn) = scan step in place {
        # the causal transformer reads all steps again instead of keeping its keys and values
        (z, scores) = temporal(Concat(own, user, axis=1))
        word = Draw(Gather(scores, step, axis=1), temperature=text_temperature, top_k=text_top_k)
        audio = depth(Gather(z, step, axis=1), word).tokens
        # the acoustic tokens of the first step belong to no frame
        acoustic = Where(step .== 0, entries, audio[:, 1:books])
        new = Concat(Unsqueeze(word, axis=1), audio[:, 0:1], acoustic, axis=1)
        own = Where(place .== step + 1, Unsqueeze(new, axis=2), own)
        yield (word, audio)
    }
    text = words_said[0:F]'
    drawn = Rearrange(drawn, [S, N, K], [N, K, S])
    codes = Concat(drawn[:, 0:1, 0:F], drawn[:, 1:books, 1:F + 1], axis=1)
    speech = MimiDecoder(codes, tables; width=64, dim=512, strides=(4, 5, 6, 8), layers=8, heads=8,
                         context=250)
}
```

- **Fidelity:** faithful to the released Moshiko and Mimi. `Mimi` codes sound and decodes it,
  `Moshi` gives the scores of the training for given tokens of both speakers, `MoshiDialogue` is the
  whole system: the sound of the user in, the speech and the text of Moshi out. Left out: the
  tokenizer of the text, the discriminators and WavLM of the training, and the 24 further codebooks
  of Mimi, which Moshi does not use.
- **Delays:** `Delay` shifts the tokens of a speaker. `MoshiDialogue` feeds the first frame of the
  user in the second step and runs one step more than there are frames, like the official program,
  which feeds the first frame twice.
- **Streaming:** all parts are causal, but the block takes the whole recording at once, and the
  temporal transformer reads all steps again instead of keeping keys and values, with the same
  result. The depth transformer keeps them in `memories`.
- **Checked:** against the package `moshi` 0.2.13 with the released weights. `Mimi`: equal indices
  for speech, noise and a piece of 700 samples, the sound within 1.0e-6; the official frame-by-frame
  coding gives the same indices. `Moshi`: scores (-48 to 57) within 1.0e-4 for 12 frames.
  `MoshiDialogue` with the most probable tokens (`text_top_k=1, top_k=1`), for a spoken question and
  silence, 5 seconds together: all text tokens are equal and the speech agrees within 1.7e-6. Both
  say "Hello, how can I help you?", the greeting and not an answer to the question. Small models
  with random weights and a context of 6 frames agree as well, also as a batch and with tokens -1.
  The drawing at random was not compared.
- **Parameters:** `Mimi` 83,502,913; `Moshi` 7,687,729,152, as many numbers as the released file
  has: temporal transformer 6,973,366,272 with embeddings and output layer, depth transformer
  714,362,880. `MoshiDialogue` 7,771,232,065. The file of Mimi has 96,151,393 numbers, with all 32
  codebooks and averages for their training.
- **Std ops:** `Conv`, `ConvTranspose`, `ELU`, `Split`, `Linear`, `RotaryCache`, `Expand`, `arange`,
  `RotaryEmbedding`, `ScaledDotProductAttention`, `LayerNorm`, `GELU`, `Pad`, `Sum`, `ArgMin`,
  `Gather`, `Stack`, `zeros`, `Unsqueeze`, `Where`, `Embedding`, `max`, `RMSNorm`, `GatedMLP`,
  `Concat`, `TopK`, `log`, `random_uniform_like`, `GatherElements`, `ArgMax`, `Rearrange`,
  `Reshape`, `zeros_like`.
- **Local layers:** `CausalConv`, `CausalUpsample`, `ResidualUnit`, `CausalAttention`, `Bottleneck`,
  `ChannelScale`, `MimiEncoder`, `MimiDecoder`, `TokenEmbedding`, `TemporalTransformer`,
  `DepthAttention`, `Draw`, `DepthTransformer` and `Delay`.
- **ONNX:** all models export with `sinnd-onnx`: `Mimi` with 1,112 nodes, `Moshi` with 2,968,
  `MoshiDialogue` with 1,152 and a `Scan` over the steps. The weights of the last two need
  `--external-data`, and onnxruntime 1.32 has no opset 22 kernel for the random numbers, so export
  `MoshiDialogue` with `--opset 21` to run it there.

## References

- **Paper:** Alexandre Défossez, Laurent Mazaré, Manu Orsini, Amélie Royer, Patrick Pérez, Hervé
  Jégou, Edouard Grave, Neil Zeghidour, "Moshi: a speech-text foundation model for real-time
  dialogue", 2024. <https://arxiv.org/abs/2410.00037>
- **Code:** <https://github.com/kyutai-labs/moshi>
- **Reference implementation:** the official code with the weights at
  <https://huggingface.co/kyutai/moshiko-pytorch-bf16>; `MimiModel` in Hugging Face transformers,
  <https://huggingface.co/kyutai/mimi>
- **Further reading:** Doyup Lee et al., "Autoregressive Image Generation using Residual
  Quantization", CVPR 2022, <https://arxiv.org/abs/2203.01941>
