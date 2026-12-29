---
name: Whisper

authors: [Alec Radford, Jong Wook Kim, Tao Xu, Greg Brockman, Christine McLeavey, et al.]
organization: [OpenAI]
published: 2022-09-21
venue: ICML 2023
field: speech
fields: [audio, language]
tags: [transformer, encoder-decoder, speech-recognition, speech-translation, multitask, weak-supervision, zero-shot]
parameters:
  Whisper Tiny: 39M
  Whisper Base: 74M
  Whisper Small: 244M
  Whisper Medium: 769M
  Whisper Large: 1550M
  Whisper Large V3 Turbo: 809M
license: MIT
sinnd: faithful
---

# Whisper

Whisper is an encoder-decoder Transformer for automatic speech recognition, speech translation,
language identification and timestamped transcription, trained on 680,000 hours of weakly supervised
multilingual audio. Without fine-tuning for a data set it equals a supervised model on LibriSpeech
and makes 55.2 % fewer errors than that model on other English recordings.

## Purpose and applications

Speech recognizers that are trained or fine-tuned on one data set, even after pre-training without
labels, are brittle: they make about twice as many errors as a human on other recordings (Figure 2).
Whisper instead scales weakly supervised training to internet audio with transcript pairs: 680,000
hours are split into 30-second segments and the model learns to predict transcripts, translations,
language identities and timestamps through one token interface. It serves for transcripts and
subtitles of recordings of any length, for translation into English and for finding the language.

## Key innovations

- **Large-scale weak supervision (paper §2.1, Figure 11)**: 680,000 hours of audio from the
  internet, 65 % English ASR (438,218 hours), 17 % multilingual ASR (117,113 hours over 96 other
  languages) and 18 % X-to-English translation (125,739 hours). Filtering is deliberately simple:
  transcripts are matched to the spoken language by an audio language detector, duplicates and
  transcripts written by other recognizers are removed, and sources with many errors are checked by
  hand. The original models are trained without self-supervision, data augmentation or
  regularization.
- **Multitask token interface (§2.3)**: the decoder receives `<|startoftranscript|>`, one of 99
  language tokens, a task token (`<|transcribe|>` or `<|translate|>`), and optionally
  `<|notimestamps|>`. Timestamp prediction adds 1,501 tokens for 0.00 to 30.00 seconds in 20 ms
  steps, interleaved with the text; `<|nospeech|>` marks silence. One model therefore replaces
  separate parts for recognition, translation, language identification, voice activity and
  alignment.
- **Robustness from scale (§3, Tables 2 and 6)**: at the same LibriSpeech test-clean WER as a
  supervised LibriSpeech model (2.7 %), Whisper Large V2 reduces the average WER on the 13 other English test sets from 29.3 % to 12.8 %. Performance grows with the model size (Figure 8)
  and the training hours (Table 6), and under pub noise with an SNR below 10 dB Whisper is better
  than all 14 models trained on LibriSpeech (Figure 5).
- **Off-the-shelf architecture (§2.2)**: the paper keeps the encoder-decoder Transformer standard to
  isolate the effect of data and multitask supervision. Only two convolutions in front of the
  encoder adapt it to spectrograms.

## Architecture

Reference variant: Whisper Base multilingual (`openai/whisper-base`): 6 encoder and 6 decoder
layers, width 512, 8 attention heads, 2,048-wide feed-forward networks, 80 mel bins, 51,865-word
vocabulary, 448 decoder positions and 1,500 encoder positions.

| Stage | Operation | Output shape |
|---|---|---|
| Input | 16 kHz audio, 80-channel log-mel (25 ms window, 10 ms hop), 30 s, shorter recordings filled up with silence | `[N, 80, 3000]` |
| Encoder stem | Conv1d kernel 3 pad 1 80 -> 512, GELU; Conv1d kernel 3 stride 2 pad 1 512 -> 512, GELU | `[N, 512, 1500]` |
| Encoder positions | transpose and add fixed sinusoids: first half `sin(t f_i)`, second half `cos(t f_i)` | `[N, 1500, 512]` |
| Encoder blocks | 6 x (LayerNorm, self-attention, residual, LayerNorm, GELU MLP 512 -> 2048 -> 512, residual) | `[N, 1500, 512]` |
| Encoder output | final LayerNorm | `[N, 1500, 512]` |
| Decoder input | token ids `[N, S]` plus learned position table `[448, 512]` | `[N, S, 512]` |
| Decoder blocks | 6 x (LayerNorm, causal self-attention, residual, LayerNorm, cross-attention over encoder output, residual, LayerNorm, GELU MLP, residual) | `[N, S, 512]` |
| Output | final LayerNorm, logits = hidden * token table^T (weight tying, no bias) | `[N, S, 51865]` |

Every attention layer splits `512` channels into 8 heads of 64; the self- and cross-attention
projections have biases on query, value and output, and no bias on the key projection. The encoder
uses 1,500 tokens at 20 ms per token (3,000 mel frames at 10 ms, stride 2 after two convolutions);
the decoder self-attention is causal and its cross-attention is full over all 1,500 encoder tokens.
The shared token table has 51,865 rows: 50,257 word pieces of a byte-level BPE as in GPT-2, but
fitted to many languages, the end and the start token, 99 languages, 6 tokens for tasks and control
and 1,501 timestamps.

The checkpoint has 245 tensors and 72,593,920 float32 values: 71,825,920 parameters plus the frozen
1,500 x 512 sinusoidal encoder position table (768,000 values), which the block computes at run
time. The parameters are 26,554,880 token embeddings, 229,376 learned decoder positions, 19,822,592
encoder values and 25,218,048 decoder-block values, plus 1,024 final decoder layer-norm values. The
paper's 74M rounds the base model size.

## Features

- **Input and output:** 30 seconds of 16 kHz sound as a log-mel spectrogram, whose logarithms (base
  10) are cut off 8 below the maximum and scaled to about -1 to 1, and tokens of text and time.
- **Tasks:** transcription in 99 languages, translation into English, language identification,
  detection of silence, timestamps for each segment in steps of 20 ms.
- **Long recordings:** a window of 30 seconds moves to the last timestamp. Beam search with 5 beams,
  sampling at a higher temperature when the text repeats itself or is improbable, the probability of
  silence, the text before as a prompt and a limit for the first timestamp reduce the average WER on
  long recordings from 11.0 % to 10.0 % (Table 7).
- **Context:** the decoder can read up to 223 tokens of the text before the window.
- **Weights:** Tiny to Large as multilingual models, Tiny to Medium also for English only, Large V2,
  V3 and V3 Turbo.

## Compute and data

- **Training data:** 680,000 hours of weakly supervised internet audio, split into 30-second
  segments paired with transcripts: 438,218 hours English ASR (65 %), 117,113 hours multilingual ASR
  in 96 other languages (17 %) and 125,739 hours X-to-English translation (18 %). A part of the
  segments without speech is kept for the detection of silence.
- **Training cost:** hours are not reported. The models are trained with AdamW (β1 0.9, β2 0.98, ε
  1e-6, weight decay 0.1), gradients clipped to a norm of 1.0, 2,048 warm-up updates and then a
  linear decay of the learning rate, for 1,048,576 updates with 256 segments, two to three passes
  over the data (Appendix F); peak learning rates are 1.5e-3 Tiny, 1e-3 Base, 5e-4 Small, 2.5e-4
  Medium, 1.75e-4 Large and 2.0e-4 Large V2. Large V2 trains 655,360 updates with batch 1,024, BPE
  dropout 0.1, stochastic depth 0.1 and the LibriSpeech Basic SpecAugment policy.
- **Results:** Table 1 sizes are 39M, 74M, 244M, 769M and 1,550M for Tiny to Large. With the paper
  text normalizer (Table 2), Whisper Large V2 versus wav2vec 2.0 Large (no LM): LibriSpeech clean
  2.7 vs 2.7, LibriSpeech other 5.2 vs 6.2, and the average over all 13 English test sets but the first 12.8 vs 29.3; Tiny (39M) reaches 6.7 % on LibriSpeech test-clean. Multilingual (Table 3): 7.3 % on MLS
  (mSLAM 9.7 %), but 13.6 % on VoxPopuli (Maestro 8.1 %). Translation (Table 4): X-to-en CoVoST2
  BLEU 29.1 overall (36.2 high, 32.6 medium, 25.2 low resource groups) versus 25.2 overall for
  Maestro. Language ID (Table 5): 64.5 % accuracy on Fleurs versus 71.4 % w2v-bert-51 and 77.7 %
  mSLAM. Data scaling with the medium size (Table 6): at 681,070 hours, 9.9 % English WER, 29.2 %
  multilingual WER and 24.8 X-to-en BLEU; at 3,405 hours, 30.5 %, 92.4 % and 0.2. The model card of
  Large V3 reports 10 to 20 % fewer errors than Large V2 over many languages.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Tiny to Large | 2022 | layers of encoder and decoder, width and heads: Tiny 4, 384, 6; Base 6, 512, 8; Small 12, 768, 12; Medium 24, 1024, 16; Large 32, 1280, 20 | — |
| English-only (`.en`) | 2022 | Tiny to Medium with the vocabulary of GPT-2 (51,864 tokens); better for English, above all Tiny and Base | — |
| Large V2 | 2022 | 2.5 times more epochs (655,360 updates with 1,024 segments), with SpecAugment, stochastic depth and BPE dropout | — |
| Large V3 | 2023 | 128 mel bands, a token for Cantonese (51,866 tokens); two epochs over 1M hours with weak labels and 4M hours transcribed by Large V2 | — |
| Distil-Whisper | 2023 | keeps the encoder and only the first and the last layer of the decoder, trained on transcripts of Whisper; 756M instead of 1,550M, 5.8 times faster, within 1 point of WER on other data | — |
| Large V3 Turbo | 2024 | Large V3 with 4 instead of 32 decoder layers, fine-tuned; about 8 times faster than Large, not trained for translation | — |

## Lineage

- **Predecessors:** [Transformer](transformer.md) (encoder-decoder), [GPT-2](gpt.md) (tokenizer,
  tasks as text), [Listen, Attend and Spell](listen-attend-spell.md) (speech recognition with an
  attention decoder), SpeechStew (one model trained on many data sets). It is compared with
  [wav2vec 2.0](wav2vec-2.md), [HuBERT](hubert.md) and [Conformer](conformer.md) models.
- **Successors:** Large V2 and V3, Distil-Whisper; whisper.cpp and faster-whisper are other runtimes
  for the same weights.

## Strengths and weaknesses

### Strengths

- Robust without fine-tuning: as good as a supervised model on LibriSpeech test-clean (2.7 %) with
  less than half of its errors on the other English test sets, close to professional transcribers on 25
  recordings of Kincaid46 (§3.9).
- One model for 99 languages, translation, language and silence, controlled by a few tokens.
- Six sizes from 39M to 1,550M parameters under a free license; the network itself is a standard
  Transformer.

### Weaknesses

- Writes text that nobody said: the decoder is a language model, and it can repeat itself without
  end, as with the song in the notes. The heuristics for long recordings reduce this but do not
  remove it.
- Always reads 30 seconds, even for a single word, and is not made for streaming.
- Languages differ much with the amount of training data (WER halves for every 16-fold increase); it
  finds the language of Fleurs in 64.5 % of the cases (mSLAM 77.7 %) and is behind specialized
  models on VoxPopuli.
- The training data and the training code are not public.

## SiNND

```sinnd
import std.nn

layer Attention(x: [N, T, D], source: [N, S, D]; heads: int, causal: bool = false)
    -> (y: [N, T, D]) {
    """Multi-head attention; only the projection of the keys has no bias."""
    q = Linear(x, out=D)
    k = Linear(source, out=D, use_bias=false)
    v = Linear(source, out=D)
    y = Linear(ScaledDotProductAttention(q, k, v; heads, causal), out=D)
}

layer AudioEncoder(mel: [N, M, T]; dim: int, layers: int, heads: int) -> (audio: [N, _, dim]) {
    """
    Two convolutions, of which the second halves the number of frames, sinusoidal positions and
    pre-norm blocks: one vector for 20 ms of sound.
    """
    x = GELU(Conv(mel, out=dim, kernel=3, pad=:same))
    x = GELU(Conv(x, out=dim, kernel=3, stride=2, pad=1))'
    x = x .+ SinusoidalPositions(arange((T + 1) ÷ 2, step=1.0); dim, order=:sin_cos, shift=1.0)
    for i in 0:layers {
        h = LayerNorm(x)
        x = x + Attention(h, h; heads)
        x = x + MLP(LayerNorm(x))
    }
    audio = LayerNorm(x)
}

layer TextDecoder(@dtype(:int64) tokens: [N, L], audio: [N, S, D], words: [V, D]; layers: int,
                  heads: int, positions: int = 448) -> (y: [N, L, D]) {
    """Causal self-attention over the tokens and attention over the audio, both pre-norm."""
    param places: [positions, D]
    x = Gather(words, tokens) .+ places[0:L]
    for i in 0:layers {
        h = LayerNorm(x)
        x = x + Attention(h, h; heads, causal=true)
        x = x + Attention(LayerNorm(x), audio; heads)
        x = x + MLP(LayerNorm(x))
    }
    y = LayerNorm(x)
}

layer TimestampRules(scores: [N, V], @dtype(:int64) last: [N, 1], @dtype(:int64) before: [N, 1],
                     @dtype(:int64) latest: [N, 1], @dtype(:int64) count: [1]; eot: int,
                     first: int, limit: int = 50) -> (y: [N, V]) {
    """
    Which tokens may follow: every segment of text stands between two timestamps, which never
    decrease, and the speech starts within `limit` steps of 20 ms. A timestamp is forced when all
    of them together are more probable than any other token. `first` is the token of 0.00 s.
    """
    token = arange(V)
    stamp = token .>= first
    after = last .>= first
    pair = after .& ((before .>= first) .| (count .< 2))
    barred = (pair .& stamp) .| (after .& !pair .& (token .< eot))
    barred = barred .| (stamp .& (token .< latest + Where(after .& !pair, 0, 1)))
    barred = barred .| ((count .== 0) .& (!stamp .| (token .> first + limit)))
    allowed = Where(barred, -inf, scores)
    p = Softmax(allowed)
    stamps = Sum(Where(stamp, p, 0.0), axes=(1,), keepdims=true)
    sure = stamps .> Max(Where(stamp, 0.0, p), axes=(1,), keepdims=true)
    y = Where(sure .& !stamp, -inf, allowed)
}

model Whisper(mel: [N, mels, T], @dtype(:int64) tokens: [N, L]; vocab: int = 51865,
              mels: int = 80, dim: int = 512, heads: int = 8, layers: int = 6,
              decoder_layers: int = 6) -> (logits: [N, L, vocab]) {
    """
    Whisper Base: `logits[:, i]` scores the token after `tokens[:, i]` for the log-mel spectrogram
    of 30 seconds (`T` = 3000).
    """
    param words: [vocab, dim]
    audio = AudioEncoder(mel; dim, layers, heads)
    logits = TextDecoder(tokens, audio, words; layers=decoder_layers, heads) * words'
}

model WhisperTranscribe(mel: [N, mels, T]; vocab: int = 51865, mels: int = 80, dim: int = 512,
                        heads: int = 8, layers: int = 6, decoder_layers: int = 6, eot: int = 50257,
                        languages: int = 99, translate: bool = false, timestamps: bool = true,
                        max_len: int = 224)
    -> (text: [N, _], language: [N], no_speech: [N], confidence: [N]) {
    """
    Finds the language, then writes the text (or its English translation) with greedy decoding.
    `text` holds word pieces and timestamps up to the end token `eot`, `language` the token of
    the language, `no_speech` the probability of silence and `confidence` the mean log
    probability of the tokens.
    """
    param words: [vocab, dim]
    state silent: [vocab]
    """1 for the tokens that are never written: symbols that are not spoken and control tokens."""
    let decoder = TextDecoder(; layers=decoder_layers, heads)
    let start = eot + 1
    let task = start + languages + ifelse(translate, 1, 2)
    let first_stamp = start + languages + 7
    let P = ifelse(timestamps, 3, 4)                                    # length of the prompt
    let blank = 220                                                     # the token of " "
    audio = AudioEncoder(mel; dim, layers, heads)
    begin = Expand(arange(start + 1; start), [N, 1])
    scores = (decoder(begin, audio, words) * words')[:, 0]
    no_speech = Softmax(scores)[:, start + languages + 5]
    language = ArgMax(scores[:, start + 1:start + 1 + languages], axis=1) + start + 1
    prompt = Concat(begin, Unsqueeze(language, axis=1), Expand(arange(task + 1, start=task), [N, 1]),
                    axis=1)
    if !timestamps {
        prompt = Concat(prompt, Expand(arange(first_stamp, start=first_stamp - 1), [N, 1]), axis=1)
    }
    tokens = Concat(prompt, Expand(arange(eot + 1, start=eot), [N, max_len]), axis=1)
    count = arange(1)                                                   # tokens written so far
    latest = Expand(arange(1), [N, 1])
    ended = full([N], false)
    total = zeros([N])
    length = zeros([N])
    text = while !All(ended), max=max_len, axis=1 {
        # the causal decoder reads the text again instead of keeping its keys and values
        y = Gather(decoder(tokens, audio, words), count + P - 1, axis=1)[:, 0]
        first = (count .== 0) .& ((arange(vocab) .== blank) .| (arange(vocab) .== eot))
        scores = Where((silent .> 0.5) .| first, -inf, y * words')
        if timestamps {
            last = Gather(tokens, count + P - 1, axis=1)
            before = Gather(tokens, count + P - 2, axis=1)
            scores = TimestampRules(scores, last, before, latest, count; eot, first=first_stamp)
        }
        token = Where(ended, eot, ArgMax(scores, axis=1))
        chosen = GatherElements(LogSoftmax(scores), Unsqueeze(token, axis=1), axis=1)[:, 0]
        total = total + Where(ended, 0.0, chosen)
        length = length + Where(token .== eot, 0.0, 1.0)
        latest = Where(Unsqueeze(token, axis=1) .>= first_stamp, Unsqueeze(token, axis=1), latest)
        tokens = Where(arange(P + max_len) .== count + P, Unsqueeze(token, axis=1), tokens)
        ended = ended .| (token .== eot)
        count = count + 1
        yield token
    }
    confidence = total ./ (length + 1.0)
}
```

- **Fidelity:** faithful to the official code with the multilingual Base weights. `Whisper` gives
  the scores of all tokens; `WhisperTranscribe` is the function `decode` with its default options:
  it finds the language, writes with greedy decoding under the rules for timestamps and returns the
  probability of silence and the mean log probability. `translate=true` translates into English,
  `timestamps=false` leaves the times out. Other sizes only need `dim`, `heads`, `layers` and
  `decoder_layers`; Large V3 also `mels=128`, `vocab=51866` and `languages=100`. Left out: the
  spectrogram, the tokenizer, beam search, prompts and the window for longer recordings.
- **Decoding:** the decoder reads all tokens again at every step instead of keeping keys and values,
  which gives the same text. `silent` marks the 88 tokens that the official code suppresses.
- **Checked:** against the package `openai-whisper` 20250625 with the released weights. The scores
  (-22 to 70) differ by at most 0.018 for speech and random tokens, also for a batch, 448 tokens and
  an input of 3 seconds, and the best token is always the same. For four LibriSpeech recordings in a
  batch and a song of 20 seconds, language, all tokens and timestamps are equal with and without
  timestamps; the log probabilities agree within 1e-4 (6e-5 for speech). In the song Base finds no
  words: both write the same symbol again and again until the limit of 224 tokens.
- **Example:** "He tells us that at this festive season of the year, with Christmas and roast beef
  looming before us, similarly drawn from eating and its results occur most readily to the mind";
  the speaker says "similes drawn".
- **Parameters:** 71,825,920: tokens 26,554,880, encoder 19,822,592, decoder 25,448,448 with 229,376
  for the positions. The released file has 768,000 more, the table of the sinusoids, which the block
  computes.
- **Std ops:** `Linear`, `ScaledDotProductAttention`, `GELU`, `Conv`, `SinusoidalPositions`,
  `arange`, `LayerNorm`, `MLP`, `Gather`, `Where`, `Softmax`, `Sum`, `Max`, `Expand`, `ArgMax`,
  `Concat`, `Unsqueeze`, `full`, `zeros`, `All`, `GatherElements`, `LogSoftmax`.
- **Local layers:** `Attention`, `AudioEncoder`, `TextDecoder` and `TimestampRules`.
- **ONNX:** both models export with `sinnd-onnx`: `Whisper` with 300 nodes, `WhisperTranscribe` with
  346 and a `Loop`.

## References

- **Paper:** Alec Radford, Jong Wook Kim, Tao Xu, Greg Brockman, Christine McLeavey, Ilya Sutskever,
  "Robust Speech Recognition via Large-Scale Weak Supervision", ICML 2023.
  <https://arxiv.org/abs/2212.04356>
- **Code:** <https://github.com/openai/whisper>
- **Reference implementation:** `WhisperForConditionalGeneration` in Hugging Face transformers,
  <https://huggingface.co/openai/whisper-base>
- **Further reading:** Sanchit Gandhi, Patrick von Platen, Alexander M. Rush, "Distil-Whisper:
  Robust Knowledge Distillation via Large-Scale Pseudo Labelling", 2023,
  <https://arxiv.org/abs/2311.00430>; model cards of Large V3,
  <https://huggingface.co/openai/whisper-large-v3>, and Large V3 Turbo,
  <https://huggingface.co/openai/whisper-large-v3-turbo>
