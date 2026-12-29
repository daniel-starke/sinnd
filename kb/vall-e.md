---
name: VALL-E
authors: [Chengyi Wang, Sanyuan Chen, Yu Wu, Ziqiang Zhang, Long Zhou, et al.]
organization: [Microsoft]
published: 2023-01-05
venue: IEEE TASLP 2025
field: speech
fields: [audio]
tags: [text-to-speech, zero-shot, voice-cloning, transformer, language-model, autoregressive, non-autoregressive, audio-tokens, in-context-learning]
parameters:
  VALL-E, autoregressive model: 152.7M
  VALL-E, non-autoregressive model: 212.6M
sinnd: simplified
---

# VALL-E

VALL-E treats text to speech as a language model over the indices of the [EnCodec](encodec.md)
codec. From phonemes and a recording of three seconds, one Transformer writes the first codebook
index by index and a second one fills in the other seven, each for all frames at once. Trained on
60,000 hours of audiobooks, it speaks in voices it never heard in the training, without fine-tuning.

## Purpose and applications

Text-to-speech systems of the time predicted mel spectrograms and were trained on at most some
hundred hours of studio recordings; new voices needed fine-tuning or a separate speaker encoder, and
the quality dropped for speakers outside the training data (§1). VALL-E replaces the spectrogram by
discrete codec tokens and the regression by next-token prediction, so the recipe of large language
models applies: much more and less clean data, and a prompt instead of fine-tuning.

Uses named in the paper are speech in the voice of a short recording, speech editing and content
creation together with text models; the variety of its outputs makes it a source of training data
for speech recognition (§5.4). The approach, a language model over codec tokens, was taken up by
many later systems.

## Key innovations

- **Speech synthesis as a language model over codec tokens** (§4.1): the model estimates the
  probability of the index matrix given phonemes and the indices of a recording; the decoder of the
  codec makes the sound, so no vocoder is trained.
- **Two models for the hierarchy of the codebooks** (§4.2): the first codebook carries most of the
  sound and is written autoregressively, which also decides the length. The others follow with one
  pass each, `O(1)` instead of `O(T)` steps.
- **Prompting** (§4.3): the phonemes and the tokens of a recording of three seconds stand before the
  new sentence. The voice, and also the emotion and the room, carry over (§5.4). Without the
  acoustic prompt of the first model, the speaker similarity falls from 0.585 to 0.236 (Table 5).
- **Scale:** 60,000 hours from about 7,000 speakers with automatic transcriptions, against at most
  600 hours for earlier systems (Table 1).

## Architecture

Both models are Transformer decoders with 12 layers, 16 heads, width 1,024 and feed-forward networks
of 4,096 channels. `S` is the number of phonemes, `P` the number of frames of the recording (225 for
three seconds) and `T` that of the new speech, 75 per second.

| Stage | Operation | Output shape |
|---|---|---|
| Input | phonemes of the recording and of the new sentence; indices of the recording | `[N, S]`, `[N, 8, P]` |
| Autoregressive model | causal Transformer over phonemes, end token, first codebook | `[N, S + 1 + P + t, 1024]` |
| Drawing | one index per step until the end token | `[N, T]` |
| Second model, 7 passes | Transformer over phonemes, recording and the codebooks found so far; most probable indices | `[N, 7, T]` |
| Output | indices for the EnCodec decoder | `[N, 8, T]` |

The **autoregressive model** (§4.2.1) reads the phonemes and the first codebook as one sequence,
with an end token after each and sinusoidal positions that start again with the sound. The training
does not separate a prompt: any beginning of a recording is the prompt of its rest. The output layer
is the table of the acoustic embeddings.

The **non-autoregressive model** (§4.2.2) has one embedding table per codebook. For codebook `i` it
reads the phonemes, the recording (sum over all eight tables) and the new speech (sum over the
tables `1 ... i - 1`), and every position sees every other one. An embedding of the number `i`
gives, through a linear layer, the scale and shift after each layer normalization
(`AdaLN(h, i) = aᵢ LayerNorm(h) + bᵢ`). Output layers are again embedding tables. The training draws
one codebook per step at random.

At **inference** the phonemes of the recording must be known. In the variant VALL-E-continual the
recording is the beginning of the sentence itself.

## Features

- **Input:** phonemes (from text by a separate program) and a recording with its transcription;
  three seconds suffice, and longer prompts give a more similar voice (Table 6).
- **Output:** 8 x 10 bits per frame of 1/75 second, 6 kbps, which EnCodec turns into sound at 24
  kHz.
- **Variety:** the first codebook is drawn at random, so two calls differ in rhythm and emphasis.
  Beam search could run into endless loops (§4.3).
- **Weights:** Microsoft released neither code nor weights, only a demo page; there are independent
  implementations.

## Compute and data

- **Training data:** LibriLight, 60,000 hours of English audiobooks from about 7,000 speakers
  without transcriptions. A speech recognizer trained on 960 hours of LibriSpeech gives the phonemes
  with a resolution of 30 ms. Examples are pieces of 10 to 20 seconds; the prompt of the second
  model is another 3 seconds of the same recording (§5.1).
- **Training cost:** 16 V100 GPUs with 32 GB, 6,000 acoustic tokens per GPU and batch, 800,000 steps
  with AdamW, a warmup of 32,000 steps to `5e-4` and a linear decay.
- **LibriSpeech test-clean (Table 2; word error rate and speaker similarity):**

| Model | WER | Similarity |
|---|:--:|:--:|
| YourTTS | 7.7% | 0.337 |
| VALL-E | 5.9% | 0.580 |
| VALL-E-continual | 3.8% | 0.508 |
| Recording | 2.2% | 0.754 |

- **Listeners, LibriSpeech (Table 3):** similarity of the voice 4.38 of 5 for VALL-E, 3.45 for
  YourTTS and 4.5 for recordings; compared directly with VALL-E, YourTTS gets -0.12 and the
  recordings +0.17.
- **VCTK (Tables 6 and 7):** speaker similarity 0.382, 0.423 and 0.484 with prompts of 3, 5 and 10
  seconds (YourTTS: 0.357, 0.377, 0.394); listeners give 3.81 (YourTTS 3.70, recordings 4.29).
- **Prompts of the second model (Table 4):** without prompts 19.6% WER and similarity 0.518, with
  phonemes 3.0% and 0.541, with phonemes and recording 2.8% and 0.732.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| VALL-E X | 2023 | several languages: a recording in one language and text in another; a language token controls the accent | — |
| SC VALL-E | 2023 | a style network to control emotion, speaking rate, pitch and loudness | — |
| VALL-E 2 | 2024 | groups of frames per step, and sampling that avoids repetitions; the authors report quality on par with people | — |
| VALL-E R | 2024 | ties the acoustic tokens to the phonemes in order, against skipped and repeated words; merges tokens of the first codebooks for fewer steps | — |
| MELLE | 2024 | autoregressive model over mel spectrogram frames, without quantization and without a second model | — |
| FELLE | 2025 | autoregressive model whose mel spectrogram frames come from flow matching, coarse to fine | — |
| PALLE | 2025 | writes spans of tokens in parallel in a fixed number of steps, then refines uncertain ones | — |

## Lineage

- **Predecessors:** [EnCodec](encodec.md) (tokens), AudioLM (language models over codec tokens,
  without text), [GPT-3](gpt.md) (prompts instead of fine-tuning), [Transformer](transformer.md).
- **Successors:** VALL-E X, VALL-E 2, VALL-E R, MELLE, FELLE and PALLE of the same group;
  [MusicGen](musicgen.md) writes all codebooks with one model instead of two; [F5-TTS](f5-tts.md)
  takes the same kind of prompt without tokens and without a language model;
  [CosyVoice](cosyvoice.md) writes one token per step and leaves the voice to a flow model.

## Strengths and weaknesses

### Strengths

- Speaks in a new voice after three seconds, more similar and with fewer errors than YourTTS (0.580
  against 0.337, 5.9% against 7.7% WER).
- Learns from recordings without studio quality and without manual transcriptions.
- Two plain Transformers; the length needs no predictor.
- Keeps emotion and room of the prompt without having been trained for it.

### Weaknesses

- Words may be unclear, missing or doubled, since nothing enforces the order of the phonemes (§6);
  VALL-E R and VALL-E 2 address this.
- 75 autoregressive steps per second of speech, plus seven passes of the second model.
- Mostly read English; accents outside the audiobooks are covered less well, as the lower similarity
  on VCTK shows (§6).
- Neither code nor weights, and details such as the set of phonemes are not published.
- A voice from three seconds invites misuse; the authors suggest a detector for such speech (§6).

## SiNND

```sinnd
import std.nn

layer Norm(x: [N, L, D], stage: [D] = nothing) -> (y: [N, L, D]) {
    """Layer normalization; the embedding of a `stage` gives another scale and shift (§4.2.2)."""
    y = LayerNorm(x)
    if !isnothing(stage) {
        (scale, shift) = Split(Linear(stage, out=2D), (D, D))
        y = y .* scale .+ shift
    }
}

layer Decoder(x: [N, L, D], stage: [D] = nothing, mask = nothing; layers: int, heads: int,
              hidden: int, causal: bool) -> (y: [N, L, D]) {
    """Pre-norm Transformer blocks, conditioned on the `stage` if there is one."""
    for i in 0:layers {
        x = x + MultiHeadAttention(Norm(x, stage), mask=mask; heads, causal)
        x = x + MLP(Norm(x, stage); hidden, act=ReLU)
    }
    y = Norm(x, stage)
}

layer Placed(x: [N, L, D]) -> (y: [N, L, D]) {
    """Adds sinusoidal positions that start at 0."""
    y = x .+ SinusoidalPositions(arange(L, step=1.0), dim=D)
}

layer Autoregressive(@dtype(:int64) text: [N, S], @dtype(:int64) audio: [N, T]; phonemes: int,
                     entries: int, dim: int, layers: int, heads: int, hidden: int)
    -> (logits: [N, T + 1, entries + 1]) {
    """
    Language model for the first codebook (§4.2.1). The phonemes and an end token stand before
    the indices of the sound, with positions of their own. `logits[:, t]` scores the index after
    the first `t` ones; the token `entries` ends the speech. The output layer is the table of the
    indices.
    """
    param table: [entries + 1, dim]
    words = Pad(text, pads=(0, 0, 0, 1), value=phonemes)
    x = Placed(Embedding(words; num=phonemes + 1, dim))
    h = Decoder(Concat(x, Placed(Gather(table, audio)), axis=1); layers, heads, hidden, causal=true)
    logits = h[:, S:end] * table'
}

layer NonAutoregressive(@dtype(:int64) text: [N, S], @dtype(:int64) prompt: [N, books, P],
                        @dtype(:int64) audio: [N, T], valid: [N, T],
                        @dtype(:int64) known: [N, books, T] = nothing; books: int, phonemes: int,
                        entries: int, dim: int, layers: int, heads: int, hidden: int)
    -> (codes: [N, books, T], logits: [N, books - 1, T, entries]) {
    """
    Finds the indices of the other codebooks one after the other, each for all frames at once
    (§4.2.2). The phonemes, the sum over all codebooks of the prompt and the sum over the
    codebooks found so far see each other. An output layer is the table of its codebook. `audio`
    is the first codebook; `known` replaces the indices found, as in the training. Frames with
    `valid` 0 are padding.
    """
    param stages: [books - 1, dim]
    let tables = for k in 0:books {
        yield Embedding(; num=entries, dim)
    }
    let decoder = Decoder(; layers, heads, hidden, causal=false)
    x = Placed(Embedding(text; num=phonemes, dim))
    voice = zeros([N, P, dim])
    for k in 0:books {
        voice = voice + tables[k](prompt[:, k])
    }
    seen = Pad(valid, pads=(0, S + P, 0, 0), value=1.0)
    mask = Where(Unsqueeze(seen, axis=1) .> 0.0, 0.0, -inf) .+ 0.0 * Unsqueeze(seen, axis=2)
    total = tables[0](audio)
    (found, scores) = for k in 1:books {
        h = Concat(x, Placed(Concat(voice, total, axis=1)), axis=1)
        h = decoder(h, stages[k - 1], Unsqueeze(mask, axis=1))
        score = h[:, S + P:end] * tables[k].weight'
        index = ArgMax(score, axis=2)
        if !isnothing(known) {
            index = known[:, k]
        }
        total = total + tables[k](index)
        yield (index, score)
    }
    codes = Stack(audio, found..., axis=1)
    logits = Stack(scores..., axis=1)
}

model VALLEAutoregressive(@dtype(:int64) text: [N, S], @dtype(:int64) audio: [N, T];
                          phonemes: int = 512, entries: int = 1024, dim: int = 1024,
                          layers: int = 12, heads: int = 16, hidden: int = 4096)
    -> (logits: [N, T + 1, entries + 1]) {
    """
    The first model as it is trained: `text` holds phonemes, `audio` the first codebook of the
    recording; any beginning of it serves as the prompt of the rest.
    """
    logits = Autoregressive(text, audio; phonemes, entries, dim, layers, heads, hidden)
}

model VALLENonAutoregressive(@dtype(:int64) text: [N, S], @dtype(:int64) prompt: [N, books, P],
                             @dtype(:int64) codes: [N, books, T]; books: int = 8,
                             phonemes: int = 512, entries: int = 1024, dim: int = 1024,
                             layers: int = 12, heads: int = 16, hidden: int = 4096)
    -> (logits: [N, books - 1, T, entries]) {
    """
    The second model as it is trained: `logits[:, k]` scores codebook `k + 1` of the recording
    from its first `k + 1` codebooks and three seconds of the same voice. A training step uses
    one codebook drawn at random.
    """
    logits = NonAutoregressive(text, prompt, codes[:, 0], ones([N, T]), codes; books, phonemes,
                               entries, dim, layers, heads, hidden).logits
}

model VALLE(@dtype(:int64) text: [N, S], @dtype(:int64) prompt: [N, books, P]; books: int = 8,
            phonemes: int = 512, entries: int = 1024, dim: int = 1024, layers: int = 12,
            heads: int = 16, hidden: int = 4096, temperature: float = 1.0, max_frames: int = 1500)
    -> (codes: [N, books, max_frames], frames: [N]) {
    """
    Speech in the voice of a recording (§4.3). `text` holds the phonemes of the recording and
    then those of the new sentence, `prompt` the EnCodec indices of the recording. The first
    model draws the first codebook until its end token, the second one takes the most probable
    indices of the others. The first `frames` frames of each example count, 75 per second.
    """
    let speaker = Autoregressive(; phonemes, entries, dim, layers, heads, hidden)
    tokens = Pad(prompt[:, 0], pads=(0, 0, 0, max_frames))
    frames = zeros([N])
    ended = full([N], false)
    count = arange(1)                                                   # frames written so far
    while !All(ended), max=max_frames {
        # the causal decoder reads all frames again instead of keeping its keys and values
        scores = Gather(speaker(text, tokens), count + P, axis=1)[:, 0]
        noise = -log(-log(random_uniform_like(scores, low=1.2e-38)))    # Gumbel noise
        token = ArgMax(scores / temperature + noise, axis=1)
        ended = ended .| (token .== entries)
        frames = frames + Where(ended, 0.0, 1.0)
        token = Unsqueeze(Where(ended, 0, token), axis=1)
        tokens = Where(arange(P + max_frames) .== count + P, token, tokens)
        count = count + 1
    }
    valid = Where(arange(max_frames, step=1.0) .< Unsqueeze(frames, axis=1), 1.0, 0.0)
    found = NonAutoregressive(text, prompt, tokens[:, P:end], valid; books, phonemes, entries, dim,
                              layers, heads, hidden).codes
    codes = Where(Unsqueeze(valid, axis=1) .> 0.0, found, 0)
}
```

- **Fidelity:** simplified. The paper leaves open the set of phonemes, the place of the
  normalizations, the activation and how the first codebook is drawn. The block takes 512 phonemes,
  pre-norm layers, ReLU and biases from the independent implementation of Feiteng Li, and draws from
  the unchanged probabilities (`temperature=1`). `VALLEAutoregressive` and `VALLENonAutoregressive`
  give the scores of the training, `VALLE` the whole synthesis. Left out: the conversion to phonemes
  and the codec; `EnCodecDecode` with 8 codebooks ([EnCodec](encodec.md)) turns the indices into
  sound.
- **Differences to that implementation:** as in the paper, the first model is causal over the
  phonemes too (Figure 3: "only attends to left"), its output layer is the table of the embeddings,
  an end token follows the phonemes, and the output layer of every codebook is its own table, which
  gives seven shared layers and no separate one.
- **Length:** `VALLE` computes `max_frames` frames; `frames` tells how many count, and the others
  are hidden from the second model and set to 0. The decoder reads all frames again at every step
  instead of keeping keys and values, with the same result.
- **Checked:** there are no weights to compare with. With small random weights, the scores of both
  models agree with a transcription of the paper's description in PyTorch within 9.5e-6 (values up
  to 35), and the synthesis gives the same indices and lengths for batches whose examples end after
  different numbers of frames.
- **Parameters:** 365,288,448: autoregressive model 152,731,648, non-autoregressive model
  212,556,800, of which 8,388,608 are the eight tables.
- **Std ops:** `LayerNorm`, `Split`, `Linear`, `MultiHeadAttention`, `MLP`, `ReLU`,
  `SinusoidalPositions`, `arange`, `Pad`, `Embedding`, `Concat`, `Gather`, `zeros`, `Where`,
  `Unsqueeze`, `ArgMax`, `Stack`, `ones`, `full`, `All`, `log`, `random_uniform_like`.
- **Local layers:** `Norm` (with the scale and shift of the stage), `Decoder`, `Placed` (positions),
  `Autoregressive` and `NonAutoregressive`.
- **ONNX:** all models export with `sinnd-onnx`: `VALLEAutoregressive` with 267 nodes,
  `VALLENonAutoregressive` with 2,682, `VALLE` with 2,687 and a `Loop`. onnxruntime 1.32 has no
  opset 22 kernel for the random numbers, so export `VALLE` with `--opset 21` to run it there.

## References

- **Paper:** Chengyi Wang, Sanyuan Chen, Yu Wu, Ziqiang Zhang, Long Zhou, Shujie Liu, Zhuo Chen,
  Yanqing Liu, Huaming Wang, Jinyu Li, Lei He, Sheng Zhao, Furu Wei, "Neural Codec Language Models
  are Zero-Shot Text to Speech Synthesizers", IEEE Transactions on Audio, Speech and Language
  Processing 33, 2025 (first version 2023). <https://arxiv.org/abs/2301.02111>
- **Code:** none from the authors.
- **Reference implementation:** independent, by Feiteng Li, <https://github.com/lifeiteng/vall-e>
- **Further reading:** Ziqiang Zhang et al., "Speak Foreign Languages with Your Own Voice:
  Cross-Lingual Neural Codec Language Modeling" (VALL-E X), 2023,
  <https://arxiv.org/abs/2303.03926>; Daegyeom Kim et al., "SC VALL-E: Style-Controllable Zero-Shot
  Text to Speech Synthesizer", 2023, <https://arxiv.org/abs/2307.10550>; Sanyuan Chen et al.,
  "VALL-E 2: Neural Codec Language Models are Human Parity Zero-Shot Text to Speech Synthesizers",
  2024, <https://arxiv.org/abs/2406.05370>; Bing Han et al., "VALL-E R: Robust and Efficient
  Zero-Shot Text-to-Speech Synthesis via Monotonic Alignment", 2024,
  <https://arxiv.org/abs/2406.07855>; Lingwei Meng et al., "Autoregressive Speech Synthesis without
  Vector Quantization" (MELLE), ACL 2025, <https://arxiv.org/abs/2407.08551>; Hui Wang et al.,
  "FELLE: Autoregressive Speech Synthesis with Token-Wise Coarse-to-Fine Flow Matching", ACM
  Multimedia 2025, <https://arxiv.org/abs/2502.11128>; Yifan Yang et al., "Pseudo-Autoregressive
  Neural Codec Language Models for Efficient Zero-Shot Text-to-Speech Synthesis" (PALLE), ACM
  Multimedia 2025, <https://arxiv.org/abs/2504.10352>
