---
name: ImageBind
aliases: [ImageBind-Huge]
authors: [Rohit Girdhar, Alaaeldin El-Nouby, Zhuang Liu, Mannat Singh, Kalyan Vasudev Alwala, et al.]
organization: [Meta AI]
published: 2023-05-09
venue: CVPR 2023
field: multimodal
fields: [audio, vision/video]
tags: [transformer, vision-transformer, clip, joint-embedding, contrastive, zero-shot, audio, depth, thermal, imu, frozen-backbone]
parameters:
  ImageBind-Huge: 1.2B
license: CC BY-NC-SA 4.0
sinnd: faithful
---

# ImageBind

ImageBind leads six kinds of input into one space of vectors: images and videos, texts, sounds,
depth maps, thermal images and the readings of motion sensors. Every other kind is trained only with
images. Yet a sound can then be compared with a text, although the model never saw both together.

## Purpose and applications

Models such as [CLIP](clip.md) compare exactly the two kinds of data they were trained with. A
common space for many senses seemed to need data that contains all of them at once, which hardly
exists. Images, however, occur together with almost everything: videos have sound, some cameras
record depth or heat, some glasses record motion.

The vectors serve for search across senses, for classification with words instead of training, and
for combining inputs: the sum of a picture of fruits and the song of birds finds pictures of birds
among fruits. Since the image and text vectors are those of a CLIP model, finished models that
expect such vectors can be driven by sounds. The authors show this with a detector and with an image
generator.

## Key innovations

- **Images bind the senses** (§3.2): every encoder learns to match the image encoder on pairs that
  occur naturally. The match between the other senses emerges on its own.
- **Emergent zero-shot classification** (§4): sounds, depth maps, heat and motion are classified by
  texts without any such pairs in the training.
- **One construction for all** (§3.3): each input is cut into patches and read by a Transformer of
  its own; one linear layer leads into the common space.

## Architecture

Reference variant: ImageBind-Huge, the only published one. All vectors have 1,024 numbers.

| Encoder | Input | Tokens | Transformer | Factor |
|---|---|---|---|---|
| Image, video | 2 frames of 224 x 224 pixels, `[N, V, 3, 2, 224, 224]` | 256 patches of 2 x 14 x 14 | 32 blocks, width 1,280, 16 heads | 1 |
| Text | 77 tokens of CLIP, `[M, 77]` | 77 | 24 causal blocks, width 1,024, 16 heads | 100 |
| Audio | 2 seconds at 16 kHz, `[A, S, 32000]` | 228 patches of 16 x 16, every 10 | 12 blocks, width 768, 12 heads | 20 |
| Depth | disparity, `[B, 1, 224, 224]` | 196 patches of 16 x 16 | 12 blocks, width 384, 8 heads | 5 |
| Thermal | `[C, 1, 224, 224]` | 196 patches of 16 x 16 | 12 blocks, width 768, 12 heads | 10 |
| Motion | 6 channels with 2,000 readings in 5 seconds, `[K, 6, 2000]` | 250 pieces of 8 readings | 6 blocks, width 512, 8 heads | 5 |

The **image and text encoders** are the ViT-H of OpenCLIP and stay frozen. An image counts as a
video of two equal frames.

**Sound** becomes a spectrogram with 128 mel bands and 204 time steps, which is read like an image
with overlapping patches.

The **four new encoders** have one more learned key and value in every attention, which belong to no
token. The image encoder instead normalizes its tokens before the first block.

A **class token** stands for the input, in texts the end token. It is normalized, led into the
common space and scaled to length 1. The **factor** is the inverse of the temperature of the
training. It is learned for texts, where it has reached its limit of 100, and fixed for the others.
The product of two vectors is thus a score that a softmax turns into probabilities.

**Longer inputs** are cut into pieces, whose vectors are averaged. The official code takes three
pieces of a sound, and five pieces with three image sections each of a video.

## Features

- **Input:** any of the six kinds alone; they do not have to be given together.
- **Output:** one vector of 1,024 numbers for each.
- **Without training:** new classes are given as texts, or as sounds or images.
- **Compatible with CLIP:** images and texts have the vectors of the frozen OpenCLIP ViT-H.
- **Checkpoints:** one model, for research only.

## Compute and data

- **Training data:** sound from the videos of AudioSet, depth from SUN RGB-D, heat from LLVIP and
  motion from Ego4D, always with images. The two small sets SUN RGB-D and LLVIP are repeated 50 and
  25 times per epoch. Images and texts were learned by OpenCLIP before, from billions of pairs.
- **Training:** 64 epochs, for motion 8, with batches of 2,048 for sound and 512 for the others, on
  V100 or A100 GPUs.
- **Results, sound by texts:** 66.9% on ESC-50, 27.8% on VGGSound, 17.6% mean average precision on
  AudioSet. AudioCLIP, which learned from sounds with class names, has 68.6% on ESC-50.
- **Results, others by texts:** depth 54.0% on NYU-D and 35.1% on SUN RGB-D, heat 63.4% on LLVIP,
  motion 25.0% on Ego4D.
- **Results, images and videos:** 77.7% on ImageNet and 50.0% on Kinetics-400, those of OpenCLIP.
- **Text to sound:** the right one is first in 6.0% (Clotho) and 9.3% (AudioCaps) of the searches.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Smaller image encoders | 2023 | ViT-B or ViT-L of CLIP in the ablation of the paper; ViT-H is 7% better than ViT-B on depth and 4% on sound; not published | — |
| AudioCLIP | 2021 | CLIP with an encoder for sound, trained with images, sounds and class names | — |
| CLAP | 2022 | sounds and their descriptions only | [CLAP](clap.md) |
| LanguageBind | 2023 | binds the senses by texts instead of images | — |

## Lineage

- **Predecessors:** [CLIP](clip.md) and OpenCLIP (image and text encoders, contrastive training),
  [Vision Transformer](vision-transformer.md),
  [Audio Spectrogram Transformer](audio-spectrogram-transformer.md) (sound as an image), Omnivore
  (one model for images, videos and depth).
- **Successors:** LanguageBind.

## Strengths and weaknesses

### Strengths

- Compares kinds of data for which no common training data exist.
- New classes need only a text, a sound or an image.
- The encoders are independent, so another sense can be added without training the rest again.
- Models built on CLIP vectors accept the new senses at once.

### Weaknesses

- Behind models that were trained for one task, as the authors state.
- Depth was learned from rooms and heat from streets only, which limits the concepts.
- Fixed and short inputs: 2 seconds of sound, 2 frames, 5 seconds of motion.
- The license excludes commercial use.

## SiNND

```sinnd
import std.nn

layer KaldiMel(wave: [N, W]; bands: int, frames: int, rate: float, mean: float, deviation: float)
    -> (mel: [N, bands, frames]) {
    """
    Logarithm of the energies in `bands` triangular mel bands above 20 Hz, for windows of 25 ms every
    10 ms at 16 kHz, computed like in Kaldi. Missing frames at the end are filled with zeros.
    """
    let F = (W - 400) ÷ 160 + 1
    x = Gather(wave, Unsqueeze(arange(F) * 160, axis=1) .+ arange(400), axis=1)
    x = x .- Mean(x, axes=(2,), keepdims=true)
    x = x - 0.97 * Concat(x[:, :, 0:1], x[:, :, 0:399], axis=2)         # raises high frequencies
    hann = 0.5 - 0.5 * cos(arange(400, step=1.0) * (2.0 * 3.141592653589793 / 399.0))
    (re, im) = RFFT(x .* hann; length=512)
    let low = 1127.0 * log(1.0 + 20.0 / 700.0)
    let step = (1127.0 * log(1.0 + rate / 1400.0) - low) / (bands + 1)
    # position of every frequency on the mel scale, in bands
    place = (1127.0 * log(1.0 + arange(257, step=1.0) * (rate / 512.0 / 700.0)) - low) / step
    filters = max(1.0 - abs(Unsqueeze(place, axis=1) .- arange(bands + 1, start=1.0, step=1.0)), 0.0)
    x = log(max((re .* re + im .* im) * filters, 1.1920929e-7))
    mel = (Pad(x', pads=(0, 0, 0, 0, 0, frames - F)) - mean) / deviation
}

layer ExtraTokenAttention(x: [N, T, D]; heads: int) -> (y: [N, T, D]) {
    """Self-attention that also sees one learned key and value, the same for every input."""
    param key: [1, D]
    param value: [1, D]
    q = Linear(x, out=D)
    k = Concat(Linear(x, out=D), Expand(key, [N, 1, D]), axis=1)
    v = Concat(Linear(x, out=D), Expand(value, [N, 1, D]), axis=1)
    y = Linear(ScaledDotProductAttention(q, k, v; heads), out=D)
}

layer Encoder(x: [N, T, D]; layers: int, heads: int, extra: bool = false, causal: bool = false)
    -> (y: [N, T, D]) {
    """Transformer with the normalization before attention and feed-forward network, for all senses."""
    for i in 0:layers {
        h = LayerNorm(x, eps=1e-6)
        if extra {
            x = x + ExtraTokenAttention(h; heads)
        } else {
            x = x + MultiHeadAttention(h; heads, causal)
        }
        x = x + MLP(LayerNorm(x, eps=1e-6))
    }
    y = x
}

layer Embed(x: [N, D]; embed: int) -> (y: [N, embed]) {
    """Leads the state of one token into the common space, as a vector of length 1."""
    y = L2Normalize(Linear(LayerNorm(x, eps=1e-6), out=embed, use_bias=false))
}

layer WithClassToken(x: [N, P, D]) -> (y: [N, P + 1, D]) {
    """Puts a learned class token before the patches and adds learned positions."""
    param class_token: [1, D]
    param positions: [P + 1, D]
    y = Concat(Expand(class_token, [N, 1, D]), x, axis=1) .+ positions
}

layer VisionEncoder(x: [N, 3, 2, H, W]; embed: int, patch: int, width: int, layers: int, heads: int)
    -> (y: [N, embed]) {
    """Vision transformer of OpenCLIP, whose patches span two frames."""
    x = Conv(x, out=width, kernel=(2, patch, patch), stride=(2, patch, patch), use_bias=false)
    x = WithClassToken(Rearrange(x, [N, width, 1, h, w], [N, (h, w), width]))
    y = Embed(Encoder(LayerNorm(x, eps=1e-6); layers, heads)[:, 0]; embed)
}

layer TextEncoder(@dtype(:int64) ids: [N, L]; embed: int, vocab: int, width: int, layers: int, heads: int)
    -> (y: [N, embed]) {
    """Causal text transformer of OpenCLIP. The end token, the largest number, stands for the text."""
    param positions: [L, width]
    param log_scale: []
    x = Embedding(ids; num=vocab, dim=width) .+ positions
    x = Rearrange(Encoder(x; layers, heads, causal=true), [N, L, width], [(N, L), width])
    y = Embed(Gather(x, arange(N) * L + ArgMax(ids, axis=1)); embed) .* min(exp(log_scale), 100.0)
}

layer MapEncoder(x: [N, 1, H, W]; embed: int, patch: int, stride: int, width: int, layers: int,
                 heads: int, scale: float) -> (y: [N, embed]) {
    """Vision transformer for maps of a single channel: spectrograms, depth and heat."""
    x = Conv(x, out=width, kernel=patch; stride, use_bias=false)
    x = WithClassToken(LayerNorm(Rearrange(x, [N, width, h, w], [N, (h, w), width])))
    y = Embed(Encoder(x; layers, heads, extra=true)[:, 0]; embed) * scale
}

layer MotionEncoder(x: [N, C, S]; embed: int, patch: int, width: int, layers: int, heads: int,
                    scale: float) -> (y: [N, embed]) {
    """Transformer over pieces of `patch` readings of all `C` channels of the motion sensor."""
    x = Rearrange(x, [N, C, (t, patch)], [N, t, (C, patch)])
    x = WithClassToken(LayerNorm(Linear(x, out=width, use_bias=false)))
    y = Embed(Encoder(x; layers, heads, extra=true)[:, 0]; embed) * scale
}

model ImageBind(clips: [N, V, 3, 2, size, size], @dtype(:int64) ids: [M, context], sound: [A, S, samples],
                depth: [B, 1, size, size], heat: [C, 1, size, size], motion: [K, 6, readings];
                embed: int = 1024, size: int = 224, patch: int = 14, width: int = 1280,
                layers: int = 32, heads: int = 16, vocab: int = 49408, context: int = 77,
                text_width: int = 1024, text_layers: int = 24, text_heads: int = 16,
                samples: int = 32000, rate: float = 16000.0, bands: int = 128, frames: int = 204,
                mean: float = -4.268, deviation: float = 9.138, map_patch: int = 16,
                sound_stride: int = 10, sound_width: int = 768, sound_layers: int = 12,
                sound_heads: int = 12, depth_width: int = 384, depth_layers: int = 12,
                depth_heads: int = 8, heat_width: int = 768, heat_layers: int = 12,
                heat_heads: int = 12, readings: int = 2000, motion_patch: int = 8,
                motion_width: int = 512, motion_layers: int = 6, motion_heads: int = 8)
    -> (image: [N, embed], text: [M, embed], audio: [A, embed], depth_map: [B, embed],
        thermal: [C, embed], imu: [K, embed]) {
    """
    ImageBind-Huge: vectors in one space for images or videos, texts, sounds, depth maps, thermal
    images and readings of a motion sensor. Every input is a batch of its own; the product of two
    vectors scores how well they fit, and a softmax over many of them chooses.

    Args:
        clips: `V` pieces of a video of two frames each; an image is one piece with two equal frames.
        sound: `S` pieces of 2 seconds at 16 kHz.
        motion: 5 seconds of acceleration and rotation.
    """
    group "Image and video" {
        x = VisionEncoder(Rearrange(clips, [N, V, c, t, h, w], [(N, V), c, t, h, w]);
                          embed, patch, width, layers, heads)
        image = Mean(Rearrange(x, [(N, V), embed], [N, V, embed]), axes=(1,))
    }
    group "Text" {
        text = TextEncoder(ids; embed, vocab, width=text_width, layers=text_layers, heads=text_heads)
    }
    group "Audio" {
        mel = KaldiMel(Rearrange(sound, [A, S, samples], [(A, S), samples]); bands, frames, rate, mean, deviation)
        z = MapEncoder(Unsqueeze(mel, axis=1); embed, patch=map_patch, stride=sound_stride,
                       width=sound_width, layers=sound_layers, heads=sound_heads, scale=20.0)
        audio = Mean(Rearrange(z, [(A, S), embed], [A, S, embed]), axes=(1,))
    }
    group "Depth" {
        depth_map = MapEncoder(depth; embed, patch=map_patch, stride=map_patch, width=depth_width,
                               layers=depth_layers, heads=depth_heads, scale=5.0)
    }
    group "Thermal" {
        thermal = MapEncoder(heat; embed, patch=map_patch, stride=map_patch, width=heat_width,
                             layers=heat_layers, heads=heat_heads, scale=10.0)
    }
    group "Motion" {
        imu = MotionEncoder(motion; embed, patch=motion_patch, width=motion_width,
                            layers=motion_layers, heads=motion_heads, scale=5.0)
    }
}
```

- **Fidelity:** faithful to ImageBind-Huge with all six encoders, from the samples of a sound on.
  Left out: scaling and cutting of images, the choice of the pieces of a sound or video, the
  conversion of depth to disparity and the tokenizer.
- **Checked:** with the released weights against PyTorch's own attention with the extra key and
  value, put together as in the official code, and against the spectrogram of `torchaudio`. All six
  vectors agree within 6e-5 (values up to 28). The example of the official repository with three
  images, texts and sounds gives the published probabilities in all printed digits. Videos of two
  pieces agree too. Depth, heat and motion were checked with random inputs only.
- **Independent batches:** the inputs share no dimension, so the numbers of images, texts and sounds
  may differ.
- **Parameters:** 1,200,781,057: images 632,829,440, texts 354,032,641, sound 86,235,648, heat
  86,211,072, depth 21,871,872, motion 19,600,384. The released file has 5,933 numbers more: the
  causal mask and the four fixed factors.
- **Std ops:** `Gather`, `Unsqueeze`, `arange`, `Mean`, `Concat`, `cos`, `RFFT`, `log`, `max`,
  `abs`, `Pad`, `Linear`, `Expand`, `ScaledDotProductAttention`, `LayerNorm`, `MultiHeadAttention`,
  `MLP`, `L2Normalize`, `Conv`, `Rearrange`, `Embedding`, `ArgMax`, `min`, `exp`.
- **Local layers:** `KaldiMel`, `ExtraTokenAttention`, `Encoder`, `Embed`, `WithClassToken`,
  `VisionEncoder`, `TextEncoder`, `MapEncoder` and `MotionEncoder`.
- **ONNX:** exports with `sinnd-onnx`, 2,172 nodes. The weights are above 2 GB, so they need
  `--external-data` or `--weights inputs`.

## References

- **Paper:** Rohit Girdhar, Alaaeldin El-Nouby, Zhuang Liu, Mannat Singh, Kalyan Vasudev Alwala,
  Armand Joulin, Ishan Misra, "ImageBind: One Embedding Space To Bind Them All", CVPR 2023.
  <https://arxiv.org/abs/2305.05665>
- **Code:** <https://github.com/facebookresearch/ImageBind>
- **Weights:** <https://dl.fbaipublicfiles.com/imagebind/imagebind_huge.pth>
- **Further reading:** Rohit Girdhar et al., "Omnivore: A Single Model for Many Visual Modalities",
  CVPR 2022, <https://arxiv.org/abs/2201.08377>; Bin Zhu et al., "LanguageBind: Extending
  Video-Language Pretraining to N-modality by Language-based Semantic Alignment", ICLR 2024,
  <https://arxiv.org/abs/2310.01852>
