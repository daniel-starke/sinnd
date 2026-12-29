---
name: Transfusion
authors: [Chunting Zhou, Lili Yu, Arun Babu, Kushal Tirumala, Michihiro Yasunaga, et al.]
organization: [Meta, Waymo, University of Southern California]
published: 2024-08-20
venue: ICLR 2025
field: multimodal
fields: [language, generative/image]
tags: [transformer, decoder-only, llama, diffusion, latent-space, mixed-modal, text-to-image, image-captioning, classifier-free-guidance]
parameters:
  0.16B: 0.16B
  0.37B: 0.37B
  0.76B: 0.76B
  1.4B: 1.4B
  7B linear: 7B
  7B U-Net: 7.3B
sinnd: simplified
---

# Transfusion

Transfusion trains one Transformer with two losses: it predicts the next word of a text, and it
removes noise from images. Images stay continuous and are not turned into tokens of a codebook,
which would lose detail. At 7B parameters it writes text about as well as Llama 1 and draws better
than SDXL on GenEval.

## Purpose and applications

Models for both text and images either attach an image generator to a language model or turn images
into discrete tokens, as [Chameleon](chameleon.md) does. The first keeps two models, the second
loses information. Transfusion keeps one model and gives each kind of data the loss that suits it.

It draws images for texts, writes captions and continues text. After fine-tuning with only 8,000
examples it also edits images as told. The paper is a study of how such models scale; neither code
nor weights were published.

## Key innovations

- **Two losses for one Transformer** (§3): next-token prediction for text plus 5 times the noise
  prediction of [DDPM](ddpm.md) for images.
- **Mixed attention** (§3): a word sees what came before; the patches of an image also see each
  other in both directions. With linear patch layers this improves the FID from 61.3 to 20.3 (Table
  5).
- **Switching at inference** (§3): the model writes token by token until it writes "begin of image",
  then removes noise from a whole image in many steps, and goes on writing.

## Architecture

Reference variant: the 7B model with linear layers for the patches, which the paper compares with
Chameleon (§4.2). `T` is the length of text and patches together.

| Stage | Operation | Output shape |
|---|---|---|
| Image | 256 x 256 pixels, encoded by a VAE of 86M parameters, noise added | `[N, V, 8, 32, 32]` |
| Patches | 2 x 2 points become 32 numbers; the embedding of the noise step is added; linear | `[N, V, 256, 4096]` |
| Text | word vectors; the patches take their places between the marks for begin and end of an image | `[N, T, 4096]` |
| Transformer | 32 blocks of LLaMA with 32 heads and rotary positions | `[N, T, 4096]` |
| Text scores | linear | `[N, T, 32002]` |
| Noise | linear, for the patches only | `[N, V, 8, 32, 32]` |

The **Transformer** follows [LLaMA](llama.md), with SwiGLU and rotary positions.

The **larger model** of the paper (§4.4) replaces the two linear layers by the first and last blocks
of a [U-Net](u-net.md), 0.27B parameters. They improve the images at every size and allow up to 8 x
8 points per patch, so that 16 patches make an image.

**Images are drawn** in 250 steps; the training has 1,000 with the cosine schedule. Every step runs
the model with and without the text and moves the prediction away from the one without (guidance).

## Features

- **Input and output:** text and images in any order; images of 256 x 256 pixels as 256 patches,
  with U-Net layers also 64 or 16.
- **Context:** 4,096 tokens and patches.
- **Sizes:** 0.16B (16 layers, width 768), 0.37B (24, 1,024), 0.76B (24, 1,536), 1.4B (24, 2,048)
  and 7B (32, 4,096).
- **Editing:** possible after fine-tuning on examples of image, instruction and result.
- **Checkpoints:** none.

## Compute and data

- **Training data:** half text (the corpus of Llama 2), half images: 380 million licensed images
  with captions for the comparisons, 692 million for the largest model. In 80% of the pairs the text
  comes first.
- **Training:** 0.5 trillion tokens and patches in 250,000 steps for the comparisons; 2 trillion in
  500,000 steps for the largest model.
- **Results against Chameleon (7B, 0.5T tokens):** FID on COCO 16.8 against 29.6, captions 27.2
  against 18.0 CIDEr, accuracy on the tasks of Llama 2 61.5 against 59.1%. For the same FID,
  Transfusion needs 1/34 of the compute, for the same results on text 49 to 60%.
- **Results of the largest model (7.3B):** FID 6.78 on COCO, 0.63 on GenEval (SDXL 0.55, Stable
  Diffusion 3 0.68), 66.1% on the text tasks, the same as Llama 1 7B; Llama 2 7B has 66.3%.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| U-Net patch layers | 2024 | blocks of a U-Net instead of linear layers, +0.27B parameters; at 0.76B the FID improves from 20.3 to 16.7 | — |
| Less noise before captions | 2024 | at most half of the noise if the image comes before the text: captions of the 7B model from 33.7 to 35.2 CIDEr | — |
| Chameleon | 2024 | images as discrete tokens, one loss | [Chameleon](chameleon.md) |
| Show-o | 2024 | discrete image tokens filled in like masked words, with full attention between them; 1.3B | — |
| LMFusion | 2024 | keeps a finished Llama 3 frozen and adds weights of their own for images | — |
| JanusFlow | 2024 | text and rectified flow in one model, with a separate encoder for understanding images | [Janus](janus.md) |

## Lineage

- **Predecessors:** [LLaMA](llama.md) (Transformer), [DDPM](ddpm.md) (noise prediction),
  [Latent diffusion](latent-diffusion.md) (images in the space of a VAE),
  [Diffusion Transformer](diffusion-transformer.md) (patches), [Chameleon](chameleon.md) (one
  Transformer for text and images).
- **Successors:** LMFusion; [π0](pi0.md) draws the movements of a robot in the same way.

## Strengths and weaknesses

### Strengths

- No loss of detail by a codebook.
- Much better images than discrete tokens for the same compute, and better text too.
- One set of weights for text and images; only the thin patch layers are separate.
- Few patches per image are possible with U-Net layers.

### Weaknesses

- Neither code nor weights are public, and the paper leaves out details of the U-Net layers and the
  sampling.
- An image takes 250 steps with two passes each through a 7B model.
- Text suffers a little from the images: at 0.76B the accuracy falls from 53.7 to 51.7% (Table 4).
- Images seen by the model during training are noisy, which hurts captions unless the noise is
  limited.
- Images of 256 x 256 pixels only.

## SiNND

```sinnd
import std.nn

layer Attention(x: [N, T, D], c: [N, T, R], s: [N, T, R], mask: [N, 1, T, T]; heads: int) -> (y: [N, T, D]) {
    """Self-attention of LLaMA with rotary positions, but with a mask of its own."""
    q = RotaryEmbedding(Linear(x, out=D, use_bias=false), c, s; heads)
    k = RotaryEmbedding(Linear(x, out=D, use_bias=false), c, s; heads)
    v = Linear(x, out=D, use_bias=false)
    y = Linear(ScaledDotProductAttention(q, k, v, mask; heads), out=D, use_bias=false)
}

layer Patches(images: [N, V, C, H, W], t: [N, V]; patch: int, dim: int) -> (y: [N, V, (H / patch) * (W / patch), dim]) {
    """The linear encoder: `patch` x `patch` points of a noisy latent, plus the embedding of its step `t`, become a vector."""
    let a = patch
    let b = patch
    x = Rearrange(images, [N, V, C, (h, a), (w, b)], [N, V, (h, w), (C, a, b)])
    y = Linear(x .+ Unsqueeze(SinusoidalPositions(t, dim=C * patch^2, order=:cos_sin), axis=2), out=dim)
}

layer Network(@dtype(:int64) ids: [N, T], images: [N, V, C, H, W], t: [N, V]; vocab: int, dim: int, layers: int,
              heads: int, hidden: int, patch: int) -> (y: [N, T, dim], noise: [N, V, C, H, W]) {
    """
    One transformer for words and patches. A token sees all tokens before it, and a patch also the
    later patches of its image. The id `vocab` marks the places of the patches.
    """
    let h = H / patch
    let w = W / patch
    let S = V * h * w
    param words: [vocab, dim]
    here = ids .== vocab
    number = max(CumSum(Where(here, 1, 0), axis=1) - 1, 0)
    row = min(number, S - 1) .+ Unsqueeze(arange(N) * S, axis=1)
    x = Rearrange(Patches(images, t; patch, dim), [N, V, P, dim], [(N, V, P), dim])
    x = Where(Unsqueeze(here, axis=2), Gather(x, row), Gather(words, min(ids, vocab - 1)))

    # every image gets a number, every word -1
    image = Where(here, FloorDiv(number, h * w), -1)
    same = (Unsqueeze(image, axis=2) .== Unsqueeze(image, axis=1)) .& Unsqueeze(here, axis=2)
    seen = same .| (Unsqueeze(arange(T), axis=1) .>= arange(T))
    mask = Unsqueeze(Where(seen, 0.0, -inf), axis=1)
    (c, s) = RotaryCache(Expand(arange(T, step=1.0), [N, T]); dim=dim / heads)
    for i in 0:layers {
        x = x + Attention(RMSNorm(x), c, s, mask; heads)
        x = x + GatedMLP(RMSNorm(x); hidden)
    }
    y = RMSNorm(x)

    # the states at the marks, in order, are decoded to the noise by a linear layer
    is_mark = Unsqueeze(Where(here, number, -1), axis=1) .== Unsqueeze(arange(S), axis=1)
    place = ArgMax(Where(is_mark, 1, 0), axis=2)
    z = Gather(Rearrange(y, [N, T, dim], [(N, T), dim]), place .+ Unsqueeze(arange(N) * T, axis=1))
    let a = patch
    let b = patch
    noise = Rearrange(Linear(z, out=C * patch^2), [N, (V, h, w), (C, a, b)], [N, V, C, (h, a), (w, b)])
}

model Transfusion(@dtype(:int64) ids: [N, T], images: [N, V, channels, H, W], t: [N, V]; vocab: int = 32002,
                  dim: int = 4096, layers: int = 32, heads: int = 32, hidden: int = 11008,
                  channels: int = 8, patch: int = 2) -> (logits: [N, T, vocab], noise: [N, V, channels, H, W]) {
    """
    Transfusion 7B with linear layers for the patches. `images` holds `V` latents of 32x32 points with
    the noise of the steps `t` (0 to 999); in `ids` each is <BOI>, 256 times the mark `vocab` and <EOI>.
    `logits[:, i]` scores the token after `ids[:, i]`, `noise` is the noise in the images.
    """
    (y, noise) = Network(ids, images, t; vocab, dim, layers, heads, hidden, patch)
    logits = Linear(y, out=vocab, use_bias=false)
}

model TransfusionPaint(@dtype(:int64) prompt: [N, P], start: [N, channels, H, W]; vocab: int = 32002,
                       dim: int = 4096, layers: int = 32, heads: int = 32, hidden: int = 11008,
                       channels: int = 8, patch: int = 2, trained: int = 1000, steps: int = 250,
                       guidance: float = 5.0) -> (latent: [N, channels, H, W]) {
    """
    Draws the latent of an image for a text from the noise `start` with `steps` steps of DDPM and the
    cosine schedule. `prompt` ends with <BOI>. A second pass knows only <BOI> and the image, and
    `guidance` moves the prediction away from it.
    """
    let S = (H / patch) * (W / patch)
    let stride = trained / steps
    let levels = for i in 0:trained + 1 { yield cos((1.0 * i / trained + 0.008) / 1.008 * 1.5707963267948966)^2 }
    let logs = for i in 0:trained { yield log(1.0 - min(1.0 - levels[i + 1] / levels[i], 0.999)) }
    let (times, scale, share, sigma) = for i in 0:steps {
        # one step leads over `stride` steps of the training
        let kept = exp(sum(logs[0:(i + 1) * stride]))
        let before = exp(sum(logs[0:i * stride]))
        let beta = 1.0 - kept / before
        yield ((i + 1) * stride - 1.0, 1.0 / sqrt(1.0 - beta), beta / sqrt(1.0 - kept),
               sqrt(beta * (1.0 - before) / (1.0 - kept)))
    }
    let network = Network(; vocab, dim, layers, heads, hidden, patch)
    marks = Expand(arange(vocab + 1, start=vocab), [N, S])
    given = Concat(prompt, marks, axis=1)
    empty = Concat(prompt[:, P - 1:P], marks, axis=1)
    x = start
    scan (t, a, b, d) in (const(times), const(scale), const(share), const(sigma)), reverse=true {
        (_, e) = network(given, Unsqueeze(x, axis=1), Expand(t, [N, 1]))
        (_, f) = network(empty, Unsqueeze(x, axis=1), Expand(t, [N, 1]))
        eps = f[:, 0] + guidance * (e[:, 0] - f[:, 0])
        x = a .* (x - b .* eps) + d .* random_normal_like(x)
    }
    latent = x
}
```

- **Fidelity:** simplified. The block has the 7B model with linear patch layers and its drawing of
  images. The paper does not say how the noise step is embedded, whether the linear layers have
  offsets, how the 250 steps are chosen and which variance they use. The block takes sines and
  cosines of the length of a patch, offsets, every fourth step and the variance of the posterior.
  Left out: the VAE, whose layers are not described, the tokenizer and the U-Net layers. The
  vocabulary is that of Llama 2 with two marks for begin and end of an image.
- **Checked:** against `LlamaModel` of `transformers` with the attention mask of the paper (Figure
  4), with random weights at a reduced size. For two images per text at different places, scores and
  noise agree within 1e-5. The drawing agrees with `DDPMScheduler` of `diffusers` (cosine schedule,
  trailing steps) within 2e-5 of the largest value over ten steps. Results of the paper cannot be
  repeated without weights.
- **Guidance:** the pass without text sees only the mark "begin of image" and the patches, as in
  Chameleon, whose factor 5 the paper takes over.
- **Parameters:** 6,738,698,272, of which the patch layers have 266,272. `TransfusionPaint` has
  6,607,618,080, since it does not need the text scores.
- **Std ops:** `RotaryEmbedding`, `Linear`, `ScaledDotProductAttention`, `Rearrange`, `Unsqueeze`,
  `SinusoidalPositions`, `max`, `CumSum`, `Where`, `min`, `arange`, `Gather`, `FloorDiv`,
  `RotaryCache`, `Expand`, `RMSNorm`, `GatedMLP`, `ArgMax`, `sqrt`, `Concat`, `const`,
  `random_normal_like`.
- **Local layers:** `Attention`, `Patches` and `Network`.
- **ONNX:** exports with `sinnd-onnx`, 677 nodes for `Transfusion` and 29 for `TransfusionPaint`,
  whose `Scan` holds the network twice. The weights are above 2 GB, so they need `--external-data`
  or `--weights inputs`.

## References

- **Paper:** Chunting Zhou, Lili Yu, Arun Babu, Kushal Tirumala, Michihiro Yasunaga, Leonid Shamis,
  Jacob Kahn, Xuezhe Ma, Luke Zettlemoyer, Omer Levy, "Transfusion: Predict the Next Token and
  Diffuse Images with One Multi-Modal Model", ICLR 2025. <https://arxiv.org/abs/2408.11039>
- **Code:** none from the authors. An independent implementation with flow matching instead of DDPM:
  <https://github.com/lucidrains/transfusion-pytorch>
- **Further reading:** Weijia Shi et al., "LMFusion: Adapting Pretrained Language Models for
  Multimodal Generation", 2024, <https://arxiv.org/abs/2412.15188>; Jinheng Xie et al., "Show-o: One
  Single Transformer to Unify Multimodal Understanding and Generation", ICLR 2025,
  <https://arxiv.org/abs/2408.12528>
