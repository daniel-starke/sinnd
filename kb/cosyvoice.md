---
name: CosyVoice
aliases: [CosyVoice 2, CosyVoice2-0.5B]
authors: [Zhihao Du, Qian Chen, Shiliang Zhang, Kai Hu, Heng Lu, et al.]
organization: [Alibaba]
published: 2024-07-07
field: speech
fields: [language, audio]
tags: [text-to-speech, zero-shot, language-model, speech-tokens, finite-scalar-quantization, flow-matching, classifier-free-guidance, streaming, vocoder, voice-conversion, multilingual]
parameters:
  CosyVoice 2 (language model): 506M
  CosyVoice 2 (flow): 113M
  CosyVoice 2 (vocoder): 20.8M
  CosyVoice 2 (speech tokenizer): 124M
license: Apache 2.0
sinnd: faithful
---

# CosyVoice

CosyVoice speaks a text in the voice of a short recording. A language model writes 25 speech tokens
per second, which hold what is said and how, and a flow matching model turns them into a spectrogram
with the voice of the recording. In CosyVoice 2, the version of this sheet, the language model grows
out of Qwen2.5, and the same model speaks a whole sentence or piece by piece while the text is still
arriving.

## Purpose and applications

Language models over the tokens of a sound codec speak naturally, but their tokens describe the
sound, not the content, and many codebooks have to be predicted. Diffusion models sound good but
need the whole text and its length in advance. CosyVoice divides the work: a language model for
content and prosody, flow matching for the voice.

It is used for speech synthesis in Chinese, English, Japanese and Korean and in Chinese dialects,
for voices from a recording, for instructions such as "speak very fast", and as the voice of
assistants, which need the first sound early. Without the language model, it says a recording again
in another voice.

## Key innovations

- **Supervised speech tokens** (CosyVoice, §2.1): the tokens come from inside a speech recognizer,
  so they keep what is said and lose who says it. Tokens of codecs are learned without such a goal.
- **Finite scalar quantization** (CosyVoice 2, §2.2): 8 numbers are rounded to -1, 0 or 1, which
  gives 6,561 tokens without a codebook. All are used, against 23% of 4,096 with vector
  quantization, and the recognizer makes 10.67 instead of 18.26% errors on English from Common Voice
  (Table 4).
- **A text model as the start** (§2.3): Qwen2.5-0.5B reads plain text without phonemes. The vector
  of the speaker is no longer an input, since it also carried language and manner of speaking.
- **One model for text in pieces** (§2.3): in the training, 5 text tokens and 15 speech tokens
  alternate in a part of the examples.
- **Flow matching in chunks** (§2.4): causal convolutions and attention that ends with the chunk,
  with masks drawn at random in the training. One convolution looks 3 tokens ahead.

## Architecture

Reference variant: CosyVoice2-0.5B. The recording has `P` tokens, the new speech `T`.

| Stage | Operation | Output shape |
|---|---|---|
| Recording | log-mel spectrogram with 128 bands of the sound at 16 kHz | `[1, 100 per second, 128]` |
| Speech tokenizer | two convolutions with stride 2, 6 Transformer layers of width 1,280, 8 rounded numbers | `[1, P]` |
| Language model | start, text of the recording, new text, marker, tokens of the recording; 24 layers of width 896 | `[1, T]` |
| Token encoder | table, look-ahead, 6 layers, doubling, 4 layers | `[1, 2(P + T), 512]` |
| Flow | 10 steps from noise to a mel spectrogram | `[1, 80, 2(P + T)]` |
| Vocoder | HiFTNet for the new frames | `[1, 960 T]` |

The **language model** draws each token from the 25 best within a probability of 0.8. If the token
is among the last 10, it is drawn again from all others (repetition-aware sampling, from VALL-E 2).
It writes at least 2 and at most 20 speech tokens per text token.

The **flow** is a U-Net in name only: 14 blocks of causal convolutions and 4 Transformer layers each
keep the length, with one connection from the first to the last. It reads the noisy spectrogram, the
encoded tokens, a vector of the speaker from the network CAM++ and the known spectrogram of the
recording. Every step runs with and without these conditions (guidance 0.7), and the first steps are
the shortest.

The **vocoder** guesses the pitch from the spectrogram, makes a sound of 9 harmonics from it and
adds its spectrum in three upsampling blocks (8, 5 and 3 times). An inverse Fourier transform does
the last factor of 4.

## Features

- **Input:** a text, a recording of up to 30 seconds with its text. Without that text the voice can
  also be used for another language.
- **Control:** instructions in words before the text, marks such as `[laughter]` and `<strong>` in
  it.
- **Streaming:** both the text and the sound can come in pieces.
- **Voice conversion:** the tokens of another recording take the place of the language model.
- **Weights:** CosyVoice (300M), CosyVoice 2 (0.5B) and CosyVoice 3 (0.5B) are released.

## Compute and data

- **Training data:** the tokenizer 110,884 hours of Chinese and 99,918 hours of English; the other
  parts 130,000 hours of Chinese, 30,000 of English, 4,600 of Japanese and 2,200 of Korean, with
  texts from recognizers, and 1,500 hours with instructions.
- **LibriSpeech test-clean (Table 5):** 2.47% word errors and similarity 0.745; CosyVoice 2.89% and
  0.743, the recordings 2.66% and 0.697.
- **SEED test sets (Table 6):** 1.45% errors for Chinese, 2.57% for English and 6.83% for hard
  texts; CosyVoice 3.63, 4.29 and 11.75%, [F5-TTS](f5-tts.md) 1.56, 1.83 and 8.67%.
- **In chunks of 15 tokens (Table 8):** 1.45, 2.38 and 8.08%: only the hard texts suffer.
- **What the changes give for Chinese (Table 7):** 3.63% errors at first, 2.96% with the start from
  Qwen2.5, 2.56% without the speaker vector, 1.45% with the new tokens.
- **Japanese and Korean (Table 9):** 18.79 and 7.98% errors; Chinese characters in Japanese are
  often read as Chinese.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| CosyVoice | 2024 | tokens from vector quantization (4,096), a text encoder and a language model trained from nothing, with a speaker vector; not causal | — |
| CosyVoice 2 | 2024 | the version of this sheet | — |
| CosyVoice 3 | 2025 | tokens from another recognizer, a Diffusion Transformer as the flow, 0.5B and 1.5B, a million hours in 9 languages, rewards that are differentiable | — |
| Qwen3-TTS | 2026 | a separate family: tokens at 25 per second with a Diffusion Transformer, or 16 codebooks at 12.5 per second with a causal network for a first sound after 97 ms | — |

## Lineage

- **Predecessors:** [VALL-E](vall-e.md) (speech as a language model, voices from a recording),
  SenseVoice (the recognizer behind the tokens), Qwen2.5 (see [Qwen3](qwen3.md)), Matcha-TTS (the
  flow network), [Whisper](whisper.md) (input and form of the tokenizer), [HiFi-GAN](hifi-gan.md)
  and HiFTNet (the vocoder).
- **Successors:** CosyVoice 3.

## Strengths and weaknesses

### Strengths

- Few errors, also in long and hard texts, and a voice close to the recording.
- One model for whole sentences and for streaming, with nearly the same quality.
- Reads plain text: no phonemes, no durations.
- Start from a text model: better pronunciation in context with a small model.

### Weaknesses

- Four networks and the speaker network have to run one after the other.
- Two passes for each of 10 steps of the flow, over the recording as well.
- Weak where languages share characters (Japanese); cannot sing, and the timbre cannot be described
  in words (§6).
- More errors in English than F5-TTS (2.57 against 1.83%), as only a fifth of the training data are
  English.

## SiNND

```sinnd
import std.nn

layer Hann(; size: int) -> (y: [size]) {
    """Periodic Hann window."""
    y = 0.5 - 0.5 * cos(arange(size, step=1.0) * (2.0 * 3.141592653589793 / size))
}

layer MelBands(x: [N, F, K]; bands: int, rate: float) -> (y: [N, F, bands]) {
    """
    Energies in triangular bands that lie evenly on the mel scale of Slaney (linear below 1000 Hz,
    logarithmic above) between 0 and half the rate.
    """
    let top = 15.0 + log(rate / 2000.0) * 27.0 / log(6.4)
    m = arange(bands + 2, step=1.0) * (top / (bands + 1))
    edges = Where(m .< 15.0, m * (200.0 / 3.0), 1000.0 * exp((m - 15.0) * (log(6.4) / 27.0)))
    f = Unsqueeze(arange(K, step=1.0) * (rate / (2 * K - 2)), axis=1)
    rise = (f .- edges[0:bands]) ./ (edges[1:bands + 1] - edges[0:bands])
    fall = (edges[2:bands + 2] .- f) ./ (edges[2:bands + 2] - edges[1:bands + 1])
    y = x * (max(min(rise, fall), 0.0) .* (2.0 ./ (edges[2:bands + 2] - edges[0:bands])))
}

# --- speech tokenizer ---

layer MemoryAttention(x: [N, T, D]; heads: int, kernel: int = 31) -> (y: [N, T, D]) {
    """Attention with rotary positions, plus the values filtered over time (an FSMN memory)."""
    (c, s) = RotaryCache(Expand(arange(T, step=1.0), [N, T]), dim=D / heads)
    q = RotaryEmbedding(Linear(x, out=D), c, s; heads)
    k = RotaryEmbedding(Linear(x, out=D, use_bias=false), c, s; heads)
    v = Linear(x, out=D)
    y = Linear(ScaledDotProductAttention(q, k, v; heads), out=D)
    y = y + v + Conv(v'; out=D, kernel, groups=D, pad=:same, use_bias=false)'
}

layer SpeechTokenizer(wave: [N, W]; bands: int = 128, dim: int = 1280, layers: int = 6,
                      heads: int = 20, digits: int = 8) -> (tokens: [N, T]) {
    """
    Sound of 16 kHz to 25 tokens per second. Finite scalar quantization: `digits` numbers are
    rounded to -1, 0 or 1 and read as the digits of a number to the base 3.
    """
    let T = ((W ÷ 160 + 1) ÷ 2 + 1) ÷ 2
    s = STFT(Unsqueeze(Pad(wave, pads=(0, 200, 0, 200), mode=:reflect), axis=2), Hann(size=400), hop=160)
    x = MelBands(Sum(s .* s, axes=(3,))[:, 0:-1]; bands, rate=16000.0)
    x = log(max(x, 1e-10)) / log(10.0)
    x = (max(x, Max(x, axes=(1, 2), keepdims=true) - 8.0) + 4.0) / 4.0
    x = GELU(Conv(x', out=dim, kernel=3, stride=2, pad=1))
    x = GELU(Conv(x, out=dim, kernel=3, stride=2, pad=1))'
    for i in 0:layers {
        x = x + MemoryAttention(LayerNorm(x); heads)
        x = x + MLP(LayerNorm(x), hidden=4 * dim)
    }
    digit = round(0.999 * tanh(Linear(x, out=digits)))
    digit = Where(digit .> 0.0, 2, Where(digit .< 0.0, 0, 1))
    tokens = digit[:, :, -1]
    for i in 1:digits {
        tokens = 3 * tokens + digit[:, :, digits - 1 - i]
    }
}

# --- text to speech tokens ---

layer QwenBlock(x: [N, T, D], c: [N, T, R], s: [N, T, R]; heads: int, kv_heads: int, hidden: int)
    -> (y: [N, T, D]) {
    """Layer of Qwen2.5: grouped-query attention with rotary positions and a SwiGLU network."""
    let width = D / heads
    h = RMSNorm(x, eps=1e-6)
    q = RotaryEmbedding(Linear(h, out=D), c, s; heads)
    k = RotaryEmbedding(Linear(h, out=kv_heads * width), c, s, heads=kv_heads)
    v = Linear(h, out=kv_heads * width)
    h = x + Linear(ScaledDotProductAttention(q, k, v; heads, kv_heads, causal=true), out=D,
                   use_bias=false)
    y = h + GatedMLP(RMSNorm(h, eps=1e-6); hidden)
}

layer SpeechLM(@dtype(:int64) text: [N, S], @dtype(:int64) speech: [N, P]; vocab: int, codes: int,
               dim: int, layers: int, heads: int, kv_heads: int, hidden: int)
    -> (logits: [N, P + 1, codes + 3]) {
    """
    The language model reads start, text, a second marker and speech. The logits after the marker
    and after every speech token score the next speech token; the last three mean the end.
    """
    param markers: [2, dim]
    x = Concat(Expand(markers[0:1], [N, 1, dim]), Embedding(text; num=vocab, dim),
               Expand(markers[1:2], [N, 1, dim]), Embedding(speech; num=codes + 3, dim), axis=1)
    (c, s) = RotaryCache(Expand(arange(S + P + 2, step=1.0), [N, S + P + 2]), dim=dim / heads,
                         theta=1000000.0)
    for i in 0:layers {
        x = QwenBlock(x, c, s; heads, kv_heads, hidden)
    }
    logits = Linear(RMSNorm(x, eps=1e-6)[:, S + 1:end], out=codes + 3)
}

layer DrawToken(logits: [N, V], recent: [N, V]; top_p: float, top_k: int) -> (token: [N]) {
    """
    Repetition-aware sampling of VALL-E 2: draws from the `top_k` best tokens within `top_p` of the
    probability. A token that is among the `recent` ones is drawn again from all others.
    """
    (p, order) = TopK(Softmax(logits), k=top_k)
    noise = -log(-log(random_uniform_like(p, low=1.2e-38)))             # Gumbel noise
    best = ArgMax(Where(CumSum(p, axis=1) - p .< top_p, log(p), -inf) + noise, axis=1, keepdims=true)
    first = GatherElements(order, best, axis=1)
    again = Where(arange(V) .== first, -inf, logits)
    again = ArgMax(again - log(-log(random_uniform_like(again, low=1.2e-38))), axis=1)
    repeated = GatherElements(recent, first, axis=1)[:, 0] .> 0.0
    token = Where(repeated, again, first[:, 0])
}

# --- speech tokens to a mel spectrogram ---

layer ChunkMask(places: [T]; chunk: int) -> (y: [T, T]) {
    """0 for all frames up to the end of the own chunk, minus infinity for later ones."""
    index = floor(places / chunk)
    y = Where(Unsqueeze(index, axis=0) .<= Unsqueeze(index, axis=1), 0.0, -inf)
}

layer RelativeBlock(x: [N, T, D], places: [T]; heads: int, hidden: int, chunk: int)
    -> (y: [N, T, D]) {
    """Transformer layer with the relative positions of Transformer-XL."""
    let width = D / heads
    param u: [heads, 1, width]
    param v: [heads, 1, width]
    distance = Concat(Max(places) .- places, -places[1:end], axis=0)    # T - 1, ..., 1 - T
    r = Linear(SinusoidalPositions(distance; dim=D), out=D, use_bias=false)
    h = LayerNorm(x, eps=1e-12)
    q = Rearrange(Linear(h, out=D), [N, T, (heads, width)], [N, heads, T, width])
    k = Rearrange(Linear(h, out=D), [N, T, (heads, width)], [N, heads, width, T])
    values = Rearrange(Linear(h, out=D), [N, T, (heads, width)], [N, heads, T, width])
    r = Rearrange(r, [M, (heads, width)], [heads, width, M])
    scores = ((q .+ u) * k + RelativeShift((q .+ v) * r; cols=T)) / sqrt(width)
    if chunk > 0 {
        scores = scores .+ ChunkMask(places; chunk)
    }
    h = x + Linear(Rearrange(Softmax(scores) * values, [N, heads, T, width], [N, T, (heads, width)]), out=D)
    y = h + MLP(LayerNorm(h, eps=1e-12); hidden, act=SiLU)
}

layer TokenEncoder(@dtype(:int64) tokens: [N, T], places: [T]; codes: int, dim: int = 512,
                   layers: int = 6, late: int = 4, heads: int = 8, hidden: int = 2048,
                   ahead: int = 3, chunk: int) -> (y: [N, 2T, dim], places: [2T]) {
    """
    Speech tokens to two vectors each. A convolution looks `ahead` tokens into the future,
    everything after it can work in chunks.
    """
    x = LayerNorm(Linear(Embedding(tokens; num=codes, dim), out=dim)) * sqrt(dim)
    h = LeakyReLU(Conv(x', out=dim, kernel=ahead + 1, pad=(0, ahead)), slope=0.01)
    x = x + Conv(h, out=dim, kernel=3, pad=(2, 0))'
    for i in 0:layers {
        x = RelativeBlock(x, places; heads, hidden, chunk)
    }
    x = Conv(Resize(x', scale=(2,)), out=dim, kernel=5, pad=(4, 0))'
    places = Reshape(Stack(2.0 * places, 2.0 * places + 1.0, axis=1), [2T])
    x = LayerNorm(Linear(x, out=dim)) * sqrt(dim)
    for i in 0:late {
        x = RelativeBlock(x, places; heads, hidden, chunk=2 * chunk)
    }
    y = LayerNorm(x)
}

layer CausalBlock(x: [N, C, F]; out: int) -> (y: [N, out, F]) {
    """Convolution that sees no later frame, normalization and Mish."""
    y = Mish(LayerNorm(Conv(x; out, kernel=3, pad=(2, 0))'))'
}

layer TimedBlock(x: [N, C, F], time: [N, E]; out: int) -> (y: [N, out, F]) {
    """Residual block of two causal convolutions, which adds the time between them."""
    h = CausalBlock(x; out) .+ Unsqueeze(Linear(Mish(time); out), axis=2)
    y = CausalBlock(h; out) + Conv(x; out, kernel=1)
}

layer FrameTransformer(x: [N, C, F], places: [F]; layers: int, heads: int, head_dim: int, chunk: int)
    -> (y: [N, C, F]) {
    """Transformer layers over the frames, without positions."""
    let inner = heads * head_dim
    x = x'
    for i in 0:layers {
        h = LayerNorm(x)
        q = Linear(h, out=inner, use_bias=false)
        k = Linear(h, out=inner, use_bias=false)
        v = Linear(h, out=inner, use_bias=false)
        if chunk > 0 {
            h = ScaledDotProductAttention(q, k, v, ChunkMask(places; chunk); heads)
        } else {
            h = ScaledDotProductAttention(q, k, v; heads)
        }
        x = x + Linear(h, out=C)
        x = x + MLP(LayerNorm(x), hidden=4C)
    }
    y = x'
}

layer VelocityModel(x: [N, M, F], speech: [N, M, F], voice: [N, M], prompt: [N, M, F], time: [N],
                    places: [F]; dim: int = 256, middle: int = 12, layers: int = 4, heads: int = 8,
                    head_dim: int = 64, chunk: int) -> (v: [N, M, F]) {
    """How the spectrogram `x` moves at the time `time`: a U-Net that never changes the length."""
    t = TimestepEmbedding(1000.0 * time, dim=4M, order=:sin_cos, shift=1.0)
    t = Linear(SiLU(Linear(t, out=4 * dim)), out=4 * dim)
    x = Concat(x, speech, Expand(Unsqueeze(voice, axis=2), [N, M, F]), prompt, axis=1)
    skip = FrameTransformer(TimedBlock(x, t, out=dim), places; layers, heads, head_dim, chunk)
    x = Conv(skip, out=dim, kernel=3, pad=(2, 0))
    for i in 0:middle {
        x = FrameTransformer(TimedBlock(x, t, out=dim), places; layers, heads, head_dim, chunk)
    }
    x = TimedBlock(Concat(x, skip, axis=1), t, out=dim)
    x = FrameTransformer(x, places; layers, heads, head_dim, chunk)
    x = CausalBlock(Conv(x, out=dim, kernel=3, pad=(2, 0)), out=dim)
    v = Conv(x, out=M, kernel=1)
}

layer SpeechFlow(@dtype(:int64) tokens: [N, T], places: [T], prompt: [N, R, M], voice: [N, E];
                 codes: int, steps: int, guidance: float, chunk: int) -> (mel: [N, M, 2T]) {
    """
    Flow matching: moves noise to the mel spectrogram of `tokens` in `steps` Euler steps, which are
    short at the beginning. `prompt` is the known spectrogram of the first frames.
    """
    voice = Linear(L2Normalize(voice), out=M)
    (h, frames) = TokenEncoder(tokens, places; codes, chunk)
    speech = Linear(h, out=M)'
    known = Pad(prompt', pads=(0, 0, 0, 0, 0, 2T - R))
    # the second half of the batch sees neither tokens nor voice nor prompt
    speech2 = Concat(speech, zeros_like(speech), axis=0)
    voice2 = Concat(voice, zeros_like(voice), axis=0)
    known2 = Concat(known, zeros_like(known), axis=0)
    let net = VelocityModel(; dim=256, chunk=2 * chunk)
    mel = random_normal_like(speech)
    for i in 0:steps {
        let now = 1.0 - cos(3.141592653589793 / 2.0 * i / steps)
        let next = 1.0 - cos(3.141592653589793 / 2.0 * (i + 1) / steps)
        v = net(Concat(mel, mel, axis=0), speech2, voice2, known2, full([2N], now), frames)
        (with, without) = Split(v, (N, N), axis=0)
        mel = mel + (next - now) * ((1.0 + guidance) * with - guidance * without)
    }
}

# --- mel spectrogram to sound ---

layer HarmonicSource(pitch: [N, F]; hop: int, harmonics: int = 9, rate: float = 24000.0)
    -> (y: [N, 1, hop * F]) {
    """
    A sound with the given pitch in Hz: sines of the pitch and its multiples for voiced frames
    (above 10 Hz), noise for the others, mixed by a linear layer.
    """
    turns = Unsqueeze(pitch, axis=2) .* arange(harmonics + 1, start=1.0, step=1.0) / rate
    phase = CumSum(turns - floor(turns), axis=1) * (2.0 * 3.141592653589793 * hop)
    sines = 0.1 * sin(Resize(phase', scale=(hop,), mode=:linear))'
    voiced = Where(Resize(Unsqueeze(pitch, axis=1), scale=(hop,))' .> 10.0, 1.0, 0.0)
    noise = random_normal_like(sines)
    sines = voiced .* sines + (voiced * 0.003 + (1.0 - voiced) * (0.1 / 3.0)) .* noise
    y = tanh(Linear(sines, out=1))'
}

layer Snake(x: [N, C, T]) -> (y: [N, C, T]) {
    """Periodic activation with a learned frequency per channel."""
    param frequency: [C, 1]
    wave = sin(frequency .* x)
    y = x + wave .* wave ./ (frequency + 1e-9)
}

layer ResBlock(x: [N, C, T]; kernel: int) -> (y: [N, C, T]) {
    """Residual block of HiFi-GAN with Snake activations."""
    for dilation in (1, 3, 5) {
        h = Conv(Snake(x); out=C, kernel, pad=:same, dilation)
        x = x + Conv(Snake(h); out=C, kernel, pad=:same)
    }
    y = x
}

layer HiFTNet(mel: [N, M, F]; dim: int = 512, strides: (int...) = (8, 5, 3), fft: int = 16,
              hop: int = 4) -> (wave: [N, _]) {
    """
    The vocoder guesses the pitch, makes a harmonic source from it and adds its spectrum in every
    upsampling block. The inverse Fourier transform does the last factor of 4.
    """
    h = mel
    for i in 0:5 {
        h = ELU(Conv(h, out=dim, kernel=3, pad=:same))
    }
    pitch = abs(Linear(h', out=1))[:, :, 0]
    source = HarmonicSource(pitch, hop=prod(strides) * hop)
    s = STFT(Pad(source, pads=(0, 0, fft / 2, 0, 0, fft / 2), mode=:reflect)', Hann(size=fft); hop)
    source = Concat(s[:, :, :, 0], s[:, :, :, 1], axis=2)'
    x = Conv(mel, out=dim, kernel=7, pad=:same)
    for (i, stride) in enumerate(strides) {
        let out = dim / 2^(i + 1)
        let rest = prod(strides[i + 1:end])
        let last = rest == 1
        x = ConvTranspose(LeakyReLU(x, slope=0.1); out, kernel=2 * stride + stride % 2, stride,
                          pad=(stride + 1) ÷ 2)
        if last {
            x = Pad(x, pads=(0, 0, 1, 0, 0, 0), mode=:reflect)
        }
        h = Conv(source; out, kernel=ifelse(last, 1, 2 * rest), stride=rest, pad=rest ÷ 2)
        x = x + ResBlock(h, kernel=ifelse(last, 11, 7))
        x = (ResBlock(x, kernel=3) + ResBlock(x, kernel=7) + ResBlock(x, kernel=11)) / 3.0
    }
    h = Conv(LeakyReLU(x, slope=0.01), out=fft + 2, kernel=7, pad=:same)'
    (level, phase) = Split(h, (fft / 2 + 1, fft / 2 + 1), axis=2)
    level = min(exp(level), 100.0)
    phase = sin(phase)
    wave = ISTFT(level .* cos(phase), level .* sin(phase), Hann(size=fft); hop)
    wave = max(min(wave, 0.99), -0.99)
}

layer LogMel(wave: [N, W]; bands: int = 80) -> (mel: [N, W ÷ 480, bands]) {
    """What the flow continues: the spectrogram of 24 kHz sound with 50 frames per second."""
    x = Unsqueeze(Pad(wave, pads=(0, 720, 0, 720), mode=:reflect), axis=2)
    s = STFT(x, Hann(size=1920), hop=480)
    magnitude = sqrt(Sum(s .* s, axes=(3,)) + 1e-9)
    mel = log(max(MelBands(magnitude; bands, rate=24000.0), 1e-5))
}

# --- models ---

model CosyVoice(@dtype(:int64) text: [1, S], @dtype(:int64) said: [1, Q], sound16: [1, W],
                sound24: [1, V], voice: [1, 192]; vocab: int = 151936, codes: int = 6561,
                dim: int = 896, layers: int = 24, heads: int = 14, kv_heads: int = 2,
                hidden: int = 4864, shortest: int = 2, longest: int = 20, top_p: float = 0.8,
                top_k: int = 25, window: int = 10, steps: int = 10, guidance: float = 0.7)
    -> (wave: [1, _]) {
    """
    CosyVoice 2: speaks `text` in the voice of a recording, given at 16 kHz and at 24 kHz, in which
    the text `said` is spoken. `voice` is the vector of the speaker network CAM++.

    Args:
        shortest: the least number of speech tokens per text token, `longest` the greatest one.
        window: how many of the last tokens count as repetitions.
    """
    let lm = SpeechLM(; vocab, codes, dim, layers, heads, kv_heads, hidden)
    heard = SpeechTokenizer(sound16)
    mel = LogMel(sound24)
    let P = max(0, min(size(heard, 1), size(mel, 1) ÷ 2))               # for tools: not negative
    let G = longest * S
    both = Concat(said, text, axis=1)
    speech = Pad(heard[:, 0:P], pads=(0, 0, 0, G))
    place = arange(P + G)
    count = arange(1)                                                   # tokens written so far
    ended = full([1], false)
    while !All(ended), max=G {
        # the causal model reads everything again instead of keeping its keys and values
        logits = Gather(lm(both, speech), P + count[0], axis=1)
        early = (arange(codes + 3) .== codes) .& (count .< shortest * S)
        close = (place .>= max(P + count - window, P)) .& (place .< P + count)
        recent = Max(Where(Unsqueeze(close, axis=1) .& (Unsqueeze(speech[0], axis=1) .== arange(codes + 3)), 1.0, 0.0),
                     axes=(0,), keepdims=true)
        token = DrawToken(Where(early, -inf, logits), recent; top_p, top_k)
        ended = token .>= codes
        speech = Where((place .== P + count) .& !ended, token, speech)
        count = count + Where(ended, 0, 1)
    }
    places = Unique(min(place, P + count - 1)).values                   # 0, 1, 2, ...
    tokens = Gather(speech, places, axis=1)
    frames = SpeechFlow(tokens, places, mel[:, 0:2P], voice; codes, steps, guidance, chunk=0)
    wave = HiFTNet(frames[:, :, 2P:end])
}

model CosyVoiceConversion(sound: [1, W], voice16: [1, V], voice24: [1, U], voice: [1, 192];
                          codes: int = 6561, steps: int = 10, guidance: float = 0.7, chunk: int = 0)
    -> (wave: [1, _]) {
    """
    Says what is said in `sound` (16 kHz) with another voice, without the language model.

    Args:
        chunk: tokens per chunk; above 0, the flow sees no later chunk (25 for streaming).
    """
    let tokenizer = SpeechTokenizer(; bands=128)
    heard = tokenizer(voice16)
    mel = LogMel(voice24)
    let P = max(0, min(size(heard, 1), size(mel, 1) ÷ 2))
    tokens = Concat(heard[:, 0:P], tokenizer(sound), axis=1)
    frames = SpeechFlow(tokens, arange(size(tokens, 1), step=1.0), mel[:, 0:2P], voice; codes, steps,
                        guidance, chunk)
    wave = HiFTNet(frames[:, :, 2P:end])
}

model CosyVoiceLM(@dtype(:int64) text: [N, S], @dtype(:int64) speech: [N, P]; vocab: int = 151936,
                  codes: int = 6561, dim: int = 896, layers: int = 24, heads: int = 14,
                  kv_heads: int = 2, hidden: int = 4864) -> (logits: [N, P + 1, codes + 3]) {
    """The language model alone: scores of the speech tokens of a text, the last one for the end."""
    logits = SpeechLM(text, speech; vocab, codes, dim, layers, heads, kv_heads, hidden)
}
```

- **Fidelity:** faithful to the released CosyVoice2-0.5B: `CosyVoice` goes from the text and the
  recording to the sound, `CosyVoiceConversion` replaces the language model by the tokens of a
  second recording, `CosyVoiceLM` is the language model alone. Left out: the text tokenizer, the
  speaker network CAM++ (its vector is an input), the normalization of texts and the caches of the
  streaming; `chunk=25` gives the flow the attention of the streaming mode.
- **Checked:** with the released weights. The speech tokens equal those of the released ONNX file;
  the scores of the language model agree with `Qwen2Model` of `transformers` within 3.8e-5, and with
  the best token in every step both write the same 140 tokens. The flow agrees with a transcription
  of the official code within 5.1e-5, also in chunks, the vocoder within 0.0014 (values up to 0.45).
  [Whisper](whisper.md) Base understands "The weather is nice today, so we will walk along the
  river." from `CosyVoice`, in the voice of a LibriSpeech speaker.
- **Noise:** the official program uses the same stored noise for the flow in every call, the block
  draws new noise. The random starting phase of the harmonic source has no effect, since the
  interpolation after it never reads the sample it changes, so the block has none.
- **Generation:** the language model reads the whole sequence again for every token instead of
  keeping keys and values.
- **Parameters:** 762,874,297 in `CosyVoice`: language model 505,803,812, tokenizer 123,714,568,
  flow 112,549,360, vocoder 20,806,557 after joining the factors of the weight normalization;
  `CosyVoiceConversion` has 257,070,485. The file of the language model also has the unused output
  layer of Qwen2.5.
- **Std ops:** `cos`, `arange`, `Where`, `exp`, `log`, `Unsqueeze`, `max`, `min`, `RotaryCache`,
  `Expand`, `RotaryEmbedding`, `Linear`, `ScaledDotProductAttention`, `Conv`, `STFT`, `Pad`, `Sum`,
  `Max`, `GELU`, `LayerNorm`, `MLP`, `round`, `tanh`, `RMSNorm`, `GatedMLP`, `Concat`, `Embedding`,
  `TopK`, `Softmax`, `random_uniform_like`, `ArgMax`, `CumSum`, `GatherElements`, `floor`,
  `SinusoidalPositions`, `Rearrange`, `RelativeShift`, `sqrt`, `SiLU`, `LeakyReLU`, `Resize`,
  `Reshape`, `Stack`, `Mish`, `TimestepEmbedding`, `L2Normalize`, `zeros_like`,
  `random_normal_like`, `full`, `Split`, `sin`, `ELU`, `abs`, `ConvTranspose`, `ISTFT`, `All`,
  `Gather`, `Unique`.
- **Local layers:** `Hann`, `MelBands`, `MemoryAttention`, `SpeechTokenizer`, `QwenBlock`,
  `SpeechLM`, `DrawToken`, `ChunkMask`, `RelativeBlock`, `TokenEncoder`, `CausalBlock`,
  `TimedBlock`, `FrameTransformer`, `VelocityModel`, `SpeechFlow`, `HarmonicSource`, `Snake`,
  `ResBlock`, `HiFTNet` and `LogMel`.
- **ONNX:** exports with `sinnd-onnx`, 13,233 nodes for `CosyVoice` (a `Loop` over the tokens, the
  10 steps written out), 13,536 for `CosyVoiceConversion` and 518 for `CosyVoiceLM`. onnxruntime can
  compute the `ScatterND` of `ISTFT` wrongly on several threads.

## References

- **Paper:** Zhihao Du, Qian Chen, Shiliang Zhang, Kai Hu, Heng Lu, Yexin Yang, Hangrui Hu, Siqi
  Zheng, Yue Gu, Ziyang Ma, Zhifu Gao, Zhijie Yan, "CosyVoice: A Scalable Multilingual Zero-shot
  Text-to-speech Synthesizer based on Supervised Semantic Tokens", 2024.
  <https://arxiv.org/abs/2407.05407>
- **Paper (CosyVoice 2):** Zhihao Du, Yuxuan Wang, Qian Chen, Xian Shi, Xiang Lv, et al., "CosyVoice
  2: Scalable Streaming Speech Synthesis with Large Language Models", 2024.
  <https://arxiv.org/abs/2412.10117>
- **Code:** <https://github.com/FunAudioLLM/CosyVoice>
- **Reference implementation:** the official code with the weights at
  <https://huggingface.co/FunAudioLLM/CosyVoice2-0.5B>; the tokenizer in PyTorch at
  <https://github.com/xingchensong/S3Tokenizer>
- **Further reading:** Zhihao Du et al., "CosyVoice 3: Towards In-the-wild Speech Generation via
  Scaling-up and Post-training", 2025, <https://arxiv.org/abs/2505.17589>; Hangrui Hu et al.,
  "Qwen3-TTS Technical Report", 2026, <https://arxiv.org/abs/2601.15621>
