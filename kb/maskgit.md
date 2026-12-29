---
name: MaskGIT
aliases: [Masked Generative Image Transformer]
authors: [Huiwen Chang, Han Zhang, Lu Jiang, Ce Liu, William T. Freeman]
organization: [Google Research]
published: 2022-02-08
venue: CVPR 2022
field: generative/image
fields: [multimodal]
tags: [transformer, masked-modeling, vector-quantization, discrete-latents, parallel-decoding, class-conditional, two-stage]
parameters:
  MaskGIT (ImageNet 256x256, with tokenizer): 227M
  MaskGIT transformer: 172.5M
  Tokenizer (f=16, 1024 codes): 54.5M
  Muse base: 3B
license: Apache-2.0
sinnd: faithful
---

# MaskGIT

MaskGIT generates images by masked visual token modeling: a bidirectional transformer predicts all
masked positions of a VQGAN code grid at once, and a confidence-ordered cosine schedule decides
which predictions to keep, so 256 tokens are produced in about 8 to 12 iterations instead of 256
autoregressive steps. Muse applies the same recipe to text-to-image generation at 512x512.

## Purpose and applications

Autoregressive image models (VQGAN, DALL-E) generate one token at a time in raster order, which is
slow and imposes an arbitrary left-to-right order on a two-dimensional grid. MaskGIT replaces the
causal decoder with a BERT-style bidirectional transformer trained on masked token prediction and a
decoding procedure that fills the grid in parallel, refining the most confident positions first. The
result is a decoding 30 to 64 times faster than that of VQGAN at a better FID. The same scheme is
the basis of the text-to-image model Muse and of the video model MAGVIT.

## Key innovations

- **Masked visual token modeling**: the transformer sees the whole grid with a random fraction of
  positions replaced by `[MASK]` and predicts the codebook entry of every masked position from the
  context in all directions. Unlike the fixed 15% of BERT, the mask ratio is drawn from the schedule
  used in decoding, so the model also learns to start from an empty canvas.
- **Iterative parallel decoding**: every step samples a code for all masked positions, keeps the
  most confident ones and masks the rest again, so later steps condition on what is already fixed.
  Gumbel noise on the confidence, annealed to zero, keeps the samples diverse.
- **Concave mask schedule**: after step `t` of `T`, the fraction `γ(t/T) = cos(π t / 2T)` of the
  tokens is still masked: few tokens are fixed in the first steps and many in the last ones. The
  cosine gave the best FID among seven schedules, with a sweet spot at 8 to 12 steps.
- **Token-level editing**: because any subset of positions can be masked and predicted, the model
  does class-conditional editing of a region, inpainting and outpainting in any direction without a
  change of the architecture or a task-specific loss.

## Architecture

Reference variant: ImageNet 256x256, a tokenizer with 1024 codes at `f = 16` (a 16x16 grid) and a
24-layer transformer of width 768 with MLPs of 3072 (8 attention heads in the paper, 16 in the
released configuration). The tokenizer is a VQGAN without attention layers: widths 128, 128, 256,
256 and 512 with two residual blocks each, average pooling in the encoder, nearest-neighbor
upsampling and a 3x3 convolution in the decoder, and two more residual blocks at the lowest
resolution on both sides; only its decoder is needed for generation. The transformer sees 257
tokens, the class token followed by the image tokens: learned token and position embeddings with a
LayerNorm, 24 post-norm BERT blocks, a dense layer with GELU and a LayerNorm. The output projection
is tied to the token embedding plus a bias, and the vocabulary has 1024 codes, 1000 ImageNet classes
and `[MASK]`, 2025 entries. Generation starts from 256 `[MASK]` tokens, runs 8 decoding steps with
the cosine schedule (251, 236, 212, 181, 142, 97, 49 and 0 tokens stay masked) and decodes the codes
of the last step.

| Stage | Operation | Output shape |
|---|---|---|
| Input | Class label, canvas of `[MASK]` | `[N]`, `[N, 256]` |
| Class token | Label + 1024, prepended | `[N, 257]` |
| Embedding | Token + position embedding, LayerNorm | `[N, 257, 768]` |
| Transformer | 24 blocks: self-attention, LayerNorm, GELU MLP of 3072, LayerNorm | `[N, 257, 768]` |
| Head | Dense, GELU, LayerNorm, tied unembedding, bias; logits of the codes | `[N, 256, 1024]` |
| Decoding | 8 steps: sample all masked tokens, mask the least confident again | `[N, 256]` |
| Tokenizer decoder | Codebook lookup, 5 levels with 4 upsamplings, conv 3x3 to RGB | `[N, 3, 256, 256]` |

## Features

- Class-conditional ImageNet generation at 256x256 (8 steps) and 512x512 (1024 tokens, 12 steps),
  with one transformer per resolution.
- Editing: the region of a bounding box is regenerated for a given class, the tokens outside stay;
  models trained on Places2 do inpainting and outpainting.
- More steps do not improve the quality further: beyond about 12 steps FID gets worse.
- The code and the configurations are public (JAX/Flax); converted weights of the tokenizer are
  available and serve as the image tokenizer of later masked generators.
- Muse extends the recipe to text-to-image with a frozen T5-XXL encoder, two tokenizers, a 3B
  transformer and a super-resolution stage; neither code nor weights were released.

## Compute and data

- **Training data:** ImageNet for the class-conditional models, Places2 for inpainting and
  outpainting; Muse uses 460M image-text pairs.
- **Training cost:** 300 epochs on ImageNet with batch size 256 on 4x4 TPU devices; Muse: 1M steps
  with batch size 512 on 512 TPU-v4 cores, about a week.
- **Results:** class-conditional ImageNet 256x256: FID 6.18 and IS 182.1 in 8 steps (VQGAN 15.78 and
  78.3 in 256 steps, BigGAN-deep 6.95), FID 4.02 and IS 355.6 when a classifier keeps the best 5% of
  the samples; 512x512: FID 7.32 in 12 steps. Muse-3B: zero-shot FID 7.88 on COCO; human raters find
  its images better aligned with the prompt 2.7 times more often than those of Stable Diffusion 1.4.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| MaskGIT 512x512 | 2022 | The same architecture on a 32x32 grid, 12 steps | — |
| MAGVIT | 2022 | Masked modeling of space-time tokens with a 3D tokenizer; one model for several video tasks | — |
| Muse | 2023 | Text-to-image: T5-XXL conditioning by cross-attention, two tokenizers with 8192 codes (`f = 16`, `f = 8`), a 32-layer super-resolution transformer, 24 + 8 steps, increasing classifier-free guidance | — |
| VAR | 2024 | Token maps of growing resolution, each predicted in parallel, instead of growing sets of tokens | [VAR](var.md) |

## Lineage

- **Predecessors:** [VQGAN](vqgan.md) (the tokenizer and the two-stage recipe), [VQ-VAE](vq-vae.md)
  (discrete latents), [BERT](bert.md) (masked token modeling), Mask-Predict (iterative parallel
  decoding in machine translation).
- **Successors:** Muse (text-to-image), MAGVIT (video), [LLaDA](llada.md) (text).

## Strengths and weaknesses

### Strengths

- Far fewer decoding steps than autoregressive token models (8 to 12 against 256 to 1024) at a
  better FID.
- Bidirectional context: every token conditions on all others, so global structure is coherent
  without a raster order, and any subset of positions can be resampled for editing.
- Simple to train: a masked-token cross-entropy loss, and one tokenizer for all resolutions.
- More diverse samples than BigGAN-deep (recall 0.51 against 0.28) at a similar FID.

### Weaknesses

- Quality is bounded by the tokenizer, whose decoder cannot recover what the code grid lost.
- Tokens fixed in an early step are never revised; the schedule, the number of steps and the
  temperature need tuning.
- Failure cases of the paper: oversmoothing and artifacts on faces, text and symmetric objects, and
  drifting colors or semantics in wide outpainting.
- The best FID needs rejection sampling with a classifier, which multiplies the cost.

## SiNND

```sinnd
import std.nn

# --- the tokenizer: a VQGAN without attention layers ---

layer TokenizerResBlock(x: [N, C, H, W]; out: int) -> (y: [N, out, H, W]) {
    """
    GroupNorm, Swish and a 3x3 convolution without bias, twice, plus the input; where the width
    changes, the skip is a 1x1 convolution of the block's own output, as in the released code.
    """
    h = Conv(SiLU(GroupNorm(x, groups=32, eps=1e-6)); out, kernel=3, pad=:same, use_bias=false)
    h = Conv(SiLU(GroupNorm(h, groups=32, eps=1e-6)); out, kernel=3, pad=:same, use_bias=false)
    if C == out {
        y = h + x
    } else {
        y = h + Conv(h; out, kernel=1, use_bias=false)
    }
}

layer TokenizerEncoder(x: [N, 3, H, W]; ch: int, dim: int) -> (z: [N, dim, H / 16, W / 16]) {
    """
    Two residual blocks per level (widths 1, 1, 2, 2 and 4 times `ch`), average pooling between
    the levels, two more blocks, GroupNorm, Swish and a 1x1 convolution.
    """
    h = Conv(x, out=ch, kernel=3, pad=:same, use_bias=false)
    for multiplier in (1, 1, 2, 2) {
        h = TokenizerResBlock(h, out=multiplier * ch)
        h = TokenizerResBlock(h, out=multiplier * ch)
        h = AvgPool(h, kernel=2)
    }
    for i in 0:4 {
        h = TokenizerResBlock(h, out=4 * ch)
    }
    z = Conv(SiLU(GroupNorm(h, groups=32, eps=1e-6)), out=dim, kernel=1)
}

layer TokenizerDecoder(@dtype(:int64) codes: [N, H, W], codebook: [K, D]; ch: int)
    -> (x: [N, 3, 16H, 16W]) {
    """
    Codebook lookup and the mirror of the encoder: a 3x3 convolution, two residual blocks, two
    blocks per level with nearest-neighbor upsampling and a 3x3 convolution between the levels,
    GroupNorm, Swish and a 3x3 convolution to RGB.
    """
    h = Conv(Rearrange(Gather(codebook, codes), [N, H, W, D], [N, D, H, W]), out=4 * ch,
             kernel=3, pad=:same)
    for i in 0:4 {
        h = TokenizerResBlock(h, out=4 * ch)
    }
    for (above, multiplier) in ((4, 2), (2, 2), (2, 1), (1, 1)) {
        h = Conv(Resize(h, scale=(2, 2)), out=above * ch, kernel=3, pad=:same)
        h = TokenizerResBlock(h, out=multiplier * ch)
        h = TokenizerResBlock(h, out=multiplier * ch)
    }
    x = Conv(SiLU(GroupNorm(h, groups=32, eps=1e-6)), out=3, kernel=3, pad=:same)
}

model MaskGITTokenizer(x: [N, 3, H, W]; ch: int = 128, dim: int = 256, codebook: int = 1024)
    -> (reconstruction: [N, 3, H, W], codes: [N, H / 16, W / 16]) {
    """
    The tokenizer: maps an image with values in [0, 1] to codes (16x16 for 256x256 pixels) and
    back. Training and image editing encode with it, generation only needs its decoder.
    """
    param embed: [codebook, dim]
    z = Rearrange(TokenizerEncoder(x; ch, dim), [N, D, Hz, Wz], [N, Hz, Wz, D])
    distance = Sum(z .* z, axes=-1, keepdims=true) .+ Sum(embed .* embed, axes=-1) .-
        2.0 * (z * embed')
    codes = ArgMin(distance, axis=-1)
    reconstruction = TokenizerDecoder(codes, embed; ch)
}

# --- the bidirectional transformer over the class token and the image tokens ---

layer BertBlock(x: [N, S, D]; heads: int, hidden: int) -> (y: [N, S, D]) {
    """Self-attention and a GELU MLP, each added to its input before a LayerNorm (post-norm)."""
    h = LayerNorm(x + MultiHeadAttention(x; heads), eps=1e-12)
    y = LayerNorm(h + Linear(GELU(Linear(h, out=hidden), approximate=:tanh), out=D), eps=1e-12)
}

layer MaskedTokenModel(@dtype(:int64) tokens: [N, S]; vocab: int, dim: int, layers: int,
                       heads: int, hidden: int) -> (logits: [N, S, vocab]) {
    """
    BERT over the tokens with learned positions: embeddings with a LayerNorm, the blocks, and a
    prediction head whose output projection is the token embedding table plus a bias.
    """
    param table: [vocab, dim]
    param positions: [S, dim]
    param bias: [vocab]
    h = LayerNorm(Gather(table, tokens) .+ positions, eps=1e-12)
    for i in 0:layers {
        h = BertBlock(h; heads, hidden)
    }
    h = LayerNorm(GELU(Linear(h, out=dim), approximate=:tanh), eps=1e-12)
    logits = h * table' .+ bias
}

# --- class-conditional generation by iterative parallel decoding ---

layer GumbelNoise(x: [S...]) -> (y: [S...]) {
    """Random values with the standard Gumbel distribution in the shape of `x`."""
    y = -log(-log(random_uniform_like(x, low=1.2e-38)))
}

model MaskGIT(@dtype(:int64) label: [N]; side: int = 16, steps: int = 8,
              temperature: float = 4.5, codebook: int = 1024, classes: int = 1000,
              dim: int = 768, layers: int = 24, heads: int = 16, hidden: int = 3072, ch: int = 128,
              embed_dim: int = 256)
    -> (image: [N, 3, 16 * side, 16 * side]) {
    """
    ImageNet generation at 256x256: starts with all `side²` tokens masked and predicts all of them
    in every step. A step samples a code for every masked token, keeps the most confident ones and
    masks the others again; the number of masked tokens follows the cosine schedule. Noise on the
    confidence, annealed to zero, makes the choice random. The decoder of the tokenizer turns the
    codes of the last step into the image.
    """
    assert steps <= side, "every step must fix at least one token"
    let count = side * side
    let masked = codebook + classes
    let predict = MaskedTokenModel(; vocab=codebook + classes + 1, dim, layers, heads, hidden)
    param embed: [codebook, embed_dim]
    class_token = Unsqueeze(label + codebook, axis=1)
    tokens = Expand(arange(masked + 1, start=masked), [N, count])
    for i in 0:steps {
        let progress = (i + 1) / (1.0 * steps)
        logits = predict(Concat(class_token, tokens, axis=1))[:, 1:end, 0:codebook]
        unknown = Equal(tokens, masked)
        codes = Where(unknown, ArgMax(logits + GumbelNoise(logits), axis=-1), tokens)
        if i < steps - 1 {
            let remaining = floor(count * cos(1.5707963267948966 * progress))
            chosen = GatherElements(Softmax(logits), Unsqueeze(codes, axis=-1), axis=-1)
            confidence = log(Where(unknown, Squeeze(chosen, axis=-1), inf))
            confidence = confidence + temperature * (1.0 - progress) * GumbelNoise(confidence)
            (lowest, _) = TopK(confidence, k=remaining + 1, largest=false)
            tokens = Where(Less(confidence, lowest[:, remaining:end]), masked, codes)
        } else {
            tokens = codes
        }
    }
    image = TokenizerDecoder(Reshape(tokens, [N, side, side]), embed; ch)
}
```

- **Fidelity:** faithful: `MaskGIT` is the class-conditional 256x256 model of the official code with
  its complete sampling loop, 203,197,676 parameters (172,457,193 in the transformer, the rest in
  the codebook and the decoder), and `MaskGITTokenizer` the whole tokenizer, 54,515,587; together
  they have 226,972,780, the 227M of the paper. With the released tokenizer weights (converted to
  PyTorch) the export gives the same codes as an own Flax transcription of the official modules for
  a 256x256 pattern and 64x96 noise, and the same reconstructions within 1.8e-5. The transformer
  weights are no longer available: at a reduced size with random weights and the same random
  numbers, the images after 5 steps match a transcription of `maskgit_transformer.py` and
  `parallel_decode.py` within 5.4e-6.
- **Details of the released code:** the 1x1 skip convolution takes the output of the block, not its
  input; the confidence noise has the temperature 4.5 `(1 - t/T)`; the number of steps defaults to 8
  as in the paper.
- **Left out:** the initial mask of the editing tasks, the training losses, and Muse.
- **Std ops:** `Conv`, `SiLU`, `GroupNorm`, `AvgPool`, `Rearrange`, `Gather`, `Resize`, `Sum`,
  `ArgMin`, `LayerNorm`, `MultiHeadAttention`, `Linear`, `GELU`, `log`, `random_uniform_like`,
  `Unsqueeze`, `Expand`, `arange`, `Concat`, `Equal`, `Where`, `ArgMax`, `GatherElements`,
  `Softmax`, `Squeeze`, `TopK`, `Less`, `Reshape`.
- **Local layers:** `TokenizerResBlock`, `TokenizerEncoder`, `TokenizerDecoder`, `BertBlock`,
  `MaskedTokenModel`, `GumbelNoise`.
- **ONNX:** both models export with `sinnd-onnx` (259 and 3914 nodes, the steps are unrolled and
  share their weights). onnxruntime has no kernel for the opset 22 version of `RandomUniformLike`,
  so `MaskGIT` runs there with `--opset 21` or lower.

## References

- **Paper:** Huiwen Chang, Han Zhang, Lu Jiang, Ce Liu, William T. Freeman, "MaskGIT: Masked
  Generative Image Transformer", CVPR 2022, <https://arxiv.org/abs/2202.04200>
- **Code:** <https://github.com/google-research/maskgit> (Apache-2.0, JAX/Flax)
- **Reference implementation:** `Transformer`
  <https://github.com/google-research/maskgit/blob/main/maskgit/nets/maskgit_transformer.py>,
  `VQVAE` <https://github.com/google-research/maskgit/blob/main/maskgit/nets/vqgan_tokenizer.py>,
  `decode` <https://github.com/google-research/maskgit/blob/main/maskgit/libml/parallel_decode.py>;
  converted tokenizer weights `maskgit-vqgan-imagenet-f16-256.bin`
  <https://huggingface.co/fun-research/TiTok>
- **Further reading:** Huiwen Chang et al., "Muse: Text-To-Image Generation via Masked Generative
  Transformers", 2023, <https://arxiv.org/abs/2301.00704>; Lijun Yu et al., "MAGVIT: Masked
  Generative Video Transformer", 2022, <https://arxiv.org/abs/2212.05199>
