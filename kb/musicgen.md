---
name: MusicGen
authors: [Jade Copet, Felix Kreuk, Itai Gat, Tal Remez, David Kant, et al.]
organization: [Meta AI]
published: 2023-06-08
venue: NeurIPS 2023
field: audio
fields: [multimodal]
tags: [text-to-music, transformer, language-model, autoregressive, audio-tokens, delay-pattern, classifier-free-guidance, cross-attention]
parameters:
  MusicGen-small (language model): 420M
  MusicGen-medium (language model): 1.84B
  MusicGen-large (language model): 3.26B
license: MIT (code), CC-BY-NC 4.0 (weights)
sinnd: faithful
---

# MusicGen

MusicGen writes music at 32 kHz from a description, and in one variant from a melody. A single
Transformer predicts all four codebooks of an [EnCodec](encodec.md) model at once, each delayed by
one step against the one before, so a second of music takes 50 steps. Listeners prefer its 3.3B
model to MusicLM, Riffusion and Mousai.

## Purpose and applications

Music needs a higher sampling rate than speech and a structure that holds over long times, and
listeners notice wrong notes at once (§1). Codecs turn a second of it into some hundred tokens, but
in several parallel streams that depend on each other. MusicLM solved this with a cascade of models.
MusicGen shows that one language model suffices if the streams are shifted against each other.

It generates music from text such as "90s rock song with a guitar riff", continues recordings, and
with the melody model gives a hummed or whistled tune another sound. The training code and the
weights are part of the AudioCraft library, which also has AudioGen for sounds.

## Key innovations

- **Codebook patterns** (§2.2): a common description for all orders in which the tokens of parallel
  codebooks can be predicted, from all at once to one after the other.
- **Delay pattern** (§2.2): codebook `k` comes `k - 1` steps later than the first. All codebooks of
  a step are predicted at once, but each knows the lower codebooks of its own frame. 30 seconds take
  1,500 steps instead of 6,000 for one token at a time, with nearly the same ratings (quality 79.69
  against 79.71, relevance 79.67 against 82.03, Table 4); without delays the quality falls to 72.21.
  The idea goes back to Kharitonov et al. (2022).
- **Melody without labels** (§2.3): the strongest pitch class of every moment of a chromagram is a
  condition next to the text. The restriction to one class keeps the model from copying the
  recording.
- **Stereo at no cost** (§4.3): the codec runs on both channels, and the eight codebooks get delays
  such that the number of steps stays the same.

## Architecture

Reference variant: MusicGen-small with 24 layers, width 1,024 and 16 heads. `S` is the number of
text tokens and `T` the number of frames, 50 per second.

| Stage | Operation | Output shape |
|---|---|---|
| Text | encoder of [T5](t5.md)-Base (frozen), linear layer | `[N, S, 1024]` |
| Tokens | 4 codebooks, codebook `k` delayed by `k` steps, start and gaps filled with token 2048 | `[N, 4, T + 4]` |
| Embedding | sum of 4 tables and sinusoidal positions | `[N, T + 4, 1024]` |
| Decoder | 24 x (causal self-attention, attention to the text, feed-forward network) | `[N, T + 4, 1024]` |
| Output | layer normalization, 4 linear layers | `[N, 4, T, 2048]` |
| Codec | decoder of EnCodec with strides 8, 5, 4, 4 | `[N, 1, 640 T]` |

The **decoder** is a pre-norm Transformer without biases in its linear layers and with GELU (the
paper says ReLU, the released configuration has GELU). The positions put the cosines before the
sines.

The **codec** is an EnCodec model for 32 kHz with one channel, 64 channels in the first layer, 640
samples per frame and four codebooks of 2,048 entries, 2.2 kbps. It is not causal and its residual
units have a plain shortcut.

In **generation**, every step draws the next index of each codebook from the 250 most probable ones.
The scores are `s₀ + 3 (s - s₀)`, where `s₀` comes from a second pass with zeros instead of the text
(classifier-free guidance); in the training the text is dropped with probability 0.2.

In the **melody model** the chromagram and the text stand before the music tokens instead of being
read by cross-attention.

## Features

- **Input:** a description in English; with the melody models also a recording, whose drums and bass
  are removed with [Demucs](demucs.md); a beginning to be continued.
- **Output:** 32 kHz, mono or stereo. The training used pieces of 30 seconds; longer music comes
  from a sliding window.
- **Sizes:** small (width 1,024, 24 layers), medium (1,536, 48 layers), large (2,048, 48 layers).
- **Released models:** small, medium, large, melody and melody-large, all also fine-tuned for
  stereo; MusicGen-Style. The weights are for non-commercial use.
- **No vocals:** voices were removed from the training data of the released models.

## Compute and data

- **Training data:** 20,000 hours of licensed music: 10,000 internal tracks and 25,000 and 365,000
  instrumental tracks from Shutterstock and Pond5, with descriptions, genre, tempo and tags. Tags
  are sometimes appended to the description, and descriptions and words dropped at random (§3.1,
  3.2).
- **Training cost:** 1M steps with 192 pieces of 30 seconds, AdamW with `β1 = 0.9`, `β2 = 0.95`,
  weight decay 0.1 and a cosine schedule, on 32, 64 and 96 GPUs for the three sizes.
- **MusicCaps (Table 1):**

| Model | FAD | KL | CLAP | Quality | Relevance |
|---|:--:|:--:|:--:|:--:|:--:|
| Riffusion | 14.8 | 2.06 | 0.19 | 79.31 | 74.20 |
| Mousai | 7.5 | 1.59 | 0.23 | 76.11 | 77.35 |
| MusicLM | 4.0 | — | — | 80.51 | 82.35 |
| Noise2Music | 2.1 | — | — | — | — |
| MusicGen 300M | 3.1 | 1.28 | 0.31 | 78.43 | 81.11 |
| MusicGen 1.5B | 3.4 | 1.23 | 0.32 | 80.74 | 83.70 |
| MusicGen 3.3B | 3.8 | 1.22 | 0.31 | 84.81 | 82.47 |

- **Released models:** trained without voices, they reach FAD 4.88 (small), 5.14 (medium), 5.48
  (large) and 4.93 (melody) on MusicCaps (model card).
- **Melody (Table 2):** the similarity of the chromagrams rises from 0.10 to 0.66 with the melody as
  condition; listeners rate the agreement 72.87 instead of 64.44 of 100.
- **Stereo (Table 3):** quality 86.73 with equal delays for both channels, 85.51 with different
  ones, 84.95 for the mono model.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| AudioGen | 2022 | the predecessor for sounds instead of music, without delays between the codebooks | — |
| MusicLM | 2023 | a cascade over semantic tokens and SoundStream tokens, conditioned on a joint embedding of music and text | — |
| MusicGen-melody | 2023 | chromagram and text as a prefix | — |
| MusicGen-stereo | 2023 | fine-tuned for 200,000 steps on both channels with eight codebooks | — |
| MAGNeT | 2024 | the same tokens, but masked and predicted in parallel in several rounds, one codebook after the other | — |
| MusicGen-Style | 2024 | a second condition from a few seconds of music in the wanted style | — |
| JASCO | 2024 | flow matching with chords, melody and drums as conditions over time | — |

## Lineage

- **Predecessors:** [EnCodec](encodec.md) (tokens and sound), AudioGen (text to sound with T5),
  [T5](t5.md) (text encoder), [Transformer](transformer.md), [VALL-E](vall-e.md) (language model
  over EnCodec tokens, with two models).
- **Successors:** MusicGen-Style, MAGNeT and JASCO; the delay between codebooks returns in
  [Moshi](moshi.md).

## Strengths and weaknesses

### Strengths

- One model instead of a cascade, and 50 steps per second of music.
- Better ratings than MusicLM: quality 84.81 against 80.51 (3.3B), relevance 83.70 against 82.35
  (1.5B).
- Control by text and melody, with open code and weights in several sizes.

### Weaknesses

- Larger is not better in everything: on the authors' own test set listeners rate the 1.5B model
  best (81.9 against 79.2 for 3.3B, Table 5), and on MusicCaps FAD gets worse with the size.
- The conditions are coarse; the authors have no fine control over how closely the music follows
  them and rely on the guidance (§6).
- Two passes per step because of the guidance, and one step after the other: 1,503 for 30 seconds.
- No voices, better results for English descriptions and for some styles of music than for others,
  and sometimes an early fade to silence (model card).

## SiNND

```sinnd
import std.nn

layer TextAttention(x: [N, S, D], bias: [N, heads, S, S]; heads: int, head_dim: int)
    -> (y: [N, S, D]) {
    """Self-attention of T5: no projection biases and unscaled scores."""
    let width = heads * head_dim
    q = Linear(x, out=width, use_bias=false)
    k = Linear(x, out=width, use_bias=false)
    v = Linear(x, out=width, use_bias=false)
    y = Linear(ScaledDotProductAttention(q, k, v, bias; heads, scale=1.0), out=D, use_bias=false)
}

layer TextEncoder(@dtype(:int64) text: [N, S], @dtype(:int64) mask: [N, S]; out: int,
                  vocab: int = 32128, dim: int = 768, layers: int = 12, heads: int = 12,
                  head_dim: int = 64, hidden: int = 3072) -> (y: [N, S, out]) {
    """The frozen encoder of T5-Base and the learned projection; padding becomes zeros."""
    x = Embedding(text; num=vocab, dim)
    bias = Where(Unsqueeze(Unsqueeze(mask, axis=1), axis=1) .== 0, -inf, 0.0)
    bias = RelativePositionBias(; heads, rows=S)() .+ bias
    for i in 0:layers {
        x = x + TextAttention(RMSNorm(x, eps=1e-6), bias; heads, head_dim)
        h = ReLU(Linear(RMSNorm(x, eps=1e-6), out=hidden, use_bias=false))
        x = x + Linear(h, out=dim, use_bias=false)
    }
    y = Where(Unsqueeze(mask, axis=2) .== 0, 0.0, Linear(RMSNorm(x, eps=1e-6); out))
}

layer MusicDecoder(@dtype(:int64) steps: [N, K, L], text: [N, S, dim]; books: int, entries: int,
                   dim: int, layers: int, heads: int) -> (logits: [N, books, L, entries]) {
    """
    One token per codebook and step, whose embeddings are added; `entries` is the token for an
    empty place. Pre-norm blocks with causal self-attention, attention to the text and a
    feed-forward network without biases, then one output layer per codebook.
    """
    x = zeros([N, L, dim])
    for k in 0:books {
        x = x + Embedding(steps[:, k]; num=entries + 1, dim)
    }
    x = x .+ SinusoidalPositions(arange(L, step=1.0); dim, order=:cos_sin, shift=1.0)
    for i in 0:layers {
        x = x + MultiHeadAttention(LayerNorm(x); heads, causal=true, use_bias=false)
        x = x + MultiHeadAttention(LayerNorm(x), text; heads, use_bias=false)
        h = GELU(Linear(LayerNorm(x), out=4 * dim, use_bias=false))
        x = x + Linear(h, out=dim, use_bias=false)
    }
    x = LayerNorm(x)
    parts = for k in 0:books {
        yield Linear(x, out=entries, use_bias=false)
    }
    logits = Stack(parts..., axis=1)
}

layer MirroredConv(x: [N, C, T]; out: int, kernel: int) -> (y: [N, out, T]) {
    """Convolution that keeps the length; its padding mirrors the signal."""
    let side = kernel ÷ 2
    y = Conv(Pad(x, pads=(0, 0, side, 0, 0, side), mode=:reflect); out, kernel)
}

layer CodecDecoder(@dtype(:int64) codes: [N, books, F]; books: int, entries: int, dim: int = 128,
                   width: int = 64, strides: (int...) = (8, 5, 4, 4))
    -> (wave: [N, 1, prod(strides) * F]) {
    """
    Decoder of the 32 kHz EnCodec: the sum of the codebook entries, two LSTM layers, then
    transposed convolutions with residual units.
    """
    z = zeros([N, F, dim])
    for k in 0:books {
        z = z + Embedding(codes[:, k]; num=entries, dim)
    }
    x = MirroredConv(z', out=width * 2^len(strides), kernel=7)
    h = x'
    for i in 0:2 {
        h = LSTM(h, hidden=width * 2^len(strides)).ys
    }
    x = x + h'
    for i in 0:len(strides) {
        let s = strides[i]
        let out = width * 2^(len(strides) - 1 - i)
        let length = size(x, 2) * s
        x = ConvTranspose(ELU(x); out, kernel=2s, stride=s)[:, :, s - s ÷ 2:s - s ÷ 2 + length]
        h = MirroredConv(ELU(x), out=out ÷ 2, kernel=3)
        x = x + Conv(ELU(h); out, kernel=1)
    }
    wave = MirroredConv(ELU(x), out=1, kernel=7)
}

model MusicGen(@dtype(:int64) text: [N, S], @dtype(:int64) mask: [N, S],
               @dtype(:int64) codes: [N, books, T]; books: int = 4, entries: int = 2048,
               dim: int = 1024, layers: int = 24, heads: int = 16)
    -> (logits: [N, books, T, entries]) {
    """
    MusicGen-small as it is trained: `logits[:, k, t]` scores the index of codebook `k` in frame
    `t`. In the delay pattern, codebook `k` comes `k` steps after the first one, so it knows the
    frames before `t` of all codebooks, and the frame `t` of the codebooks before it.
    """
    delayed = for k in 0:books {
        yield Pad(codes[:, k], pads=(0, k + 1, 0, books - 1 - k), value=entries)
    }
    y = MusicDecoder(Stack(delayed..., axis=1), TextEncoder(text, mask, out=dim); books, entries, dim,
                     layers, heads)
    parts = for k in 0:books {
        yield y[:, k, k:k + T]
    }
    logits = Stack(parts..., axis=1)
}

model MusicGenGenerate(@dtype(:int64) text: [N, S], @dtype(:int64) mask: [N, S];
                       frames: int = 1500, books: int = 4, entries: int = 2048, dim: int = 1024,
                       layers: int = 24, heads: int = 16, guidance: float = 3.0,
                       temperature: float = 1.0, top_k: int = 250)
    -> (wave: [N, 1, _], codes: [N, books, frames]) {
    """
    Music at 32 kHz from a description, 50 frames per second. Every step draws one index per
    codebook from the `top_k` most probable ones. The scores are moved away from those without a
    text, by the factor `guidance` (classifier-free guidance).
    """
    let steps = frames + books
    let decoder = MusicDecoder(; books, entries, dim, layers, heads)
    condition = TextEncoder(text, mask, out=dim)
    condition = Concat(condition, zeros_like(condition), axis=0)
    place = arange(steps)
    frame = place .- Unsqueeze(arange(books) + 1, axis=1)               # of every codebook and step
    inside = (frame .>= 0) .& (frame .< frames)
    tokens = Expand(arange(entries + 1, start=entries), [N, books, steps])
    scan step in arange(steps, start=1) {
        # the causal decoder reads all steps again instead of keeping its keys and values
        y = Gather(decoder(Concat(tokens, tokens, axis=0), condition), step - 1, axis=2)
        (with, without) = Split(y, (N, N), axis=0)
        scores = without + guidance * (with - without)
        (best, indices) = TopK(scores / temperature, k=top_k)
        noise = -log(-log(random_uniform_like(best, low=1.2e-38)))      # Gumbel noise
        drawn = GatherElements(indices, ArgMax(best + noise, axis=2, keepdims=true), axis=2)
        tokens = Where((place .== step) .& inside, drawn, tokens)
    }
    aligned = for k in 0:books {
        yield tokens[:, k, k + 1:k + 1 + frames]
    }
    codes = Stack(aligned..., axis=1)
    wave = CodecDecoder(codes; books, entries)
}
```

- **Fidelity:** faithful to MusicGen-small. `MusicGen` gives the scores of the training for a whole
  piece, `MusicGenGenerate` the way from the text tokens to the sound. Medium and large need
  `dim=1536, layers=48, heads=24` and `dim=2048, layers=48, heads=32`. Left out: the tokenizer, the
  encoder of the codec, the melody and stereo models and the continuation of recordings.
- **Text of different lengths:** as in AudioCraft, padding becomes zeros behind the text encoder,
  but the attention to it is not masked; transformers masks it.
- **Generation:** the decoder reads all steps again instead of keeping keys and values, with the
  same result. The random numbers are Gumbel noise on the scores of the `top_k` best tokens, which
  is the same as drawing from their probabilities.
- **Checked:** against transformers with the released weights. The scores (-14 to 12) agree within
  6.2e-5, also for two texts of different length. With `top_k=1`, 60 frames for "90s rock song with
  a loud electric guitar and heavy drums" give the same sound as `generate`, within 8.3e-7. With
  `top_k=250`, all codebooks vary (57 to 76 different indices in 100 frames).
- **Parameters:** `MusicGen` 530,000,000: text encoder 109,628,544 with 787,456 for the projection,
  music decoder 419,584,000. `MusicGenGenerate` 559,486,881 with 29,486,881 for the decoder of the
  codec. The released file has 591,087,174 numbers, with the encoder of the codec and a table of
  positions. The 300M of the paper are about the decoder without the attention to the text
  (100,663,296).
- **Std ops:** `Linear`, `ScaledDotProductAttention`, `Embedding`, `Where`, `Unsqueeze`,
  `RelativePositionBias`, `RMSNorm`, `ReLU`, `zeros`, `SinusoidalPositions`, `arange`,
  `MultiHeadAttention`, `LayerNorm`, `GELU`, `Stack`, `Conv`, `Pad`, `LSTM`, `ConvTranspose`, `ELU`,
  `Concat`, `zeros_like`, `Expand`, `Gather`, `Split`, `TopK`, `log`, `random_uniform_like`,
  `GatherElements`, `ArgMax`.
- **Local layers:** `TextAttention`, `TextEncoder`, `MusicDecoder`, `MirroredConv` and
  `CodecDecoder`.
- **ONNX:** both models export with `sinnd-onnx`: `MusicGen` with 731 nodes, `MusicGenGenerate` with
  337 and a `Scan` over the steps. onnxruntime 1.32 has no opset 22 kernel for the random numbers,
  so export `MusicGenGenerate` with `--opset 21` to run it there.

## References

- **Paper:** Jade Copet, Felix Kreuk, Itai Gat, Tal Remez, David Kant, Gabriel Synnaeve, Yossi Adi,
  Alexandre Défossez, "Simple and Controllable Music Generation", NeurIPS 2023.
  <https://arxiv.org/abs/2306.05284>
- **Code:** <https://github.com/facebookresearch/audiocraft>
- **Reference implementation:** `MusicgenForConditionalGeneration` in Hugging Face transformers,
  <https://huggingface.co/facebook/musicgen-small>
- **Further reading:** Felix Kreuk et al., "AudioGen: Textually Guided Audio Generation", ICLR 2023,
  <https://arxiv.org/abs/2209.15352>; Andrea Agostinelli et al., "MusicLM: Generating Music From
  Text", 2023, <https://arxiv.org/abs/2301.11325>; Alon Ziv et al., "Masked Audio Generation using a
  Single Non-Autoregressive Transformer", 2024, <https://arxiv.org/abs/2401.04577>; Simon Rouard et
  al., "Audio Conditioning for Music Generation via Discrete Bottleneck Features", ISMIR 2024,
  <https://arxiv.org/abs/2407.12563>; Or Tal et al., "Joint Audio and Symbolic Conditioning for
  Temporally Controlled Text-to-Music Generation", 2024, <https://arxiv.org/abs/2406.10970>
