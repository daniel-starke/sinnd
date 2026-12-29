---
name: OpenVLA
authors: [Moo Jin Kim, Karl Pertsch, Siddharth Karamcheti, Ted Xiao, Ashwin Balakrishna, et al.]
organization: [Stanford University, UC Berkeley, Toyota Research Institute, Google DeepMind, Physical Intelligence, MIT]
published: 2024-06-13
venue: CoRL 2024
field: robotics
fields: [multimodal]
tags: [vision-language-action, vlm, transformer, llama, dinov2, siglip, action-tokens, imitation-learning, robot-manipulation, open-weights]
parameters:
  OpenVLA-7B: 7.5B
license: MIT (code), Llama 2 Community License (weights)
sinnd: faithful
---

# OpenVLA

OpenVLA is a language model that controls robots. It sees a camera image, reads an instruction such
as "pick up the cup" and answers with seven words that stand for a movement of the arm. It was the
first such model of this size whose weights and training are open.

## Purpose and applications

Policies trained on the recordings of one robot fail when the object, the background or the
instruction changes. Models that read images and text have seen far more of the world. RT-2 showed
that such a model can learn to control a robot, but it is closed.

OpenVLA does the same with open parts, at a seventh of the size. It works with some robots of its
training data at once, and can be adapted to others with 10 to 150 demonstrations. It is a common
base for research on such vision-language-action models.

## Key innovations

- **Actions as words** (from RT-2): each of the 7 numbers of an action is rounded to one of 256
  steps, and each step is written as one of the rarest tokens of the vocabulary. The language model
  itself does not change.
- **Two views of one image**: features of DINOv2, which know where things are, stand next to those
  of SigLIP, which know what they are.
- **Many robots, one model**: 970,000 recordings from the Open X-Embodiment collection, with weights
  chosen so that no robot dominates.
- **Everything is trained**: a frozen image encoder, as is usual for vision-language models, gave
  clearly worse control.
- **Cheap adaptation**: training only low-rank additions (LoRA), 1.4% of the weights, was as good as
  training all of them.

## Architecture

| Stage | Operation | Output shape |
|---|---|---|
| Image | 224x224 pixels, normalized for each encoder | `[N, 3, 224, 224]` |
| DINOv2 | ViT-L with 4 registers, output before the last block | `[N, 256, 1024]` |
| SigLIP | ViT-SO400M, output before the last block | `[N, 256, 1152]` |
| Projector | 3 linear layers with GELU over both | `[N, 256, 4096]` |
| Text | start token, then the patches, then "In: What action should the robot take to ...? Out:" | `[N, 256 + T, 4096]` |
| Llama 2 | 32 blocks with 32 heads | `[N, 256 + T, 4096]` |
| Action | 7 tokens one after the other, each read as a number | `[N, 7]` |

The seven numbers are the change of the hand's position (3) and rotation (3), and the gripper. The
text vocabulary has 32,000 tokens; token 31,999 stands for the lowest step and 31,744 for the
highest. The steps divide the range between the 1st and the 99th percentile of each robot's
movements, so extreme values do not make them coarse.

## Features

- **Input:** one image and an instruction; no history and no joint positions.
- **Output:** one movement at a time, for a robot with one arm.
- **Speed:** about 6 actions per second on an RTX 4090 with 15 GB of memory; 7 GB with 4-bit weights
  and the same success.
- **Adaptation:** 10 to 15 hours on one A100 with LoRA.
- **Checkpoints:** OpenVLA-7B, an earlier version, and versions for the simulated tasks of LIBERO.

## Compute and data

- **Training data:** 970,000 episodes; the image and language parts were trained before as the
  Prismatic model.
- **Training:** 64 A100 for 14 days, 21,500 GPU hours, 27 passes over the data.
- **29 tasks with two robots:** 16.5 points more success than RT-2-X, which has 55B parameters.
  RT-2-X remains better when a task needs knowledge from the internet.
- **After adaptation to new robots:** the only method in the comparison with at least 50% success on
  every task. Diffusion Policy is as good or better on narrow tasks with a single instruction.
- **Quantization on 8 tasks:** 71.3% success with 16-bit, 71.9% with 4-bit weights.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| RT-2 | 2023 | the closed model from which the idea comes; up to 55B | — |
| OpenVLA v01 | 2024 | an earlier version with SigLIP only and Vicuna instead of Llama 2 | — |
| OpenVLA-OFT | 2025 | several steps at once as plain numbers with an absolute error; 97.1% on LIBERO instead of 76.5% | — |
| π0 | 2024 | a separate, smaller network draws a plan of 50 steps by flow matching | [π0](pi0.md) |

## Lineage

- **Predecessors:** RT-2, Prismatic VLMs, [LLaVA](llava.md), [LLaMA](llama.md) 2, DINOv2
  ([DINO](dino.md)), SigLIP ([CLIP](clip.md)), [Gato](gato.md).
- **Successors:** OpenVLA-OFT, [π0](pi0.md) as a parallel line.

## Strengths and weaknesses

### Strengths

- Understands instructions and copes with new objects and backgrounds.
- Weights, code and data are open.
- Can be adapted on a single GPU.
- Runs on consumer hardware when quantized.

### Weaknesses

- Slow: seven passes of a 7B model per movement, too few for quick work.
- No plan, no memory, a single camera.
- Movements are less smooth and precise than those of [Diffusion Policy](diffusion-policy.md).
- Needs the statistics of the robot to turn its words into movements.

## SiNND

```sinnd
import std.nn

# --- what the robot sees ---

layer VisionBlock(x: [N, L, D]; heads: int, hidden: int, scaled: bool) -> (y: [N, L, D]) {
    """Block of a vision transformer; DINOv2 multiplies what each part adds by a learned scale."""
    a = MultiHeadAttention(LayerNorm(x; eps=1e-6); heads)
    if scaled {
        param scale_a: [D]
        a = a .* scale_a
    }
    x = x + a
    b = MLP(LayerNorm(x; eps=1e-6); hidden)
    if scaled {
        param scale_b: [D]
        b = b .* scale_b
    }
    y = x + b
}

layer VisionEncoder(image: [N, 3, H, W]; patch: int, width: int, layers: int, heads: int,
                    hidden: int, extra: int = 0, scaled: bool = false)
    -> (y: [N, (H / patch) * (W / patch), width]) {
    """
    One token per patch. `layers` counts the blocks that run, all but the last one of the original
    model. `extra` tokens without a place in the image go along and are dropped at the end.
    """
    param places: [(H / patch) * (W / patch), width]
    x = Conv(image, out=width, kernel=patch, stride=patch)
    x = Rearrange(x, [N, D, Y, X], [N, (Y, X), D]) .+ places
    if extra > 0 {
        param others: [extra, width]
        x = Concat(Expand(others, [N, extra, width]), x, axis=1)
    }
    for _ in 0:layers {
        x = VisionBlock(x; heads, hidden, scaled)
    }
    y = x[:, extra:end]
}

layer Look(image: [N, 3, H, W]; dim: int, patch: int, dino: (int, int, int, int),
           siglip: (int, int, int, int)) -> (y: [N, (H / patch) * (W / patch), dim]) {
    """
    DINOv2 and SigLIP, given as width, blocks, heads and hidden units, look at the same patches:
    one knows where things are, the other what they are. Three linear layers join them.
    """
    colors = Rearrange(image, [N, C, H, W], [N, H, W, C])
    a = (colors .- const((0.485, 0.456, 0.406))) ./ const((0.229, 0.224, 0.225))
    a = VisionEncoder(Rearrange(a, [N, H, W, C], [N, C, H, W]); patch, width=dino[0],
                      layers=dino[1], heads=dino[2], hidden=dino[3], extra=5, scaled=true)
    b = VisionEncoder(2.0 * image - 1.0; patch, width=siglip[0], layers=siglip[1], heads=siglip[2],
                      hidden=siglip[3])
    x = Concat(a, b, axis=2)
    x = GELU(Linear(x, out=4 * (dino[0] + siglip[0])))
    y = Linear(GELU(Linear(x, out=dim)), out=dim)
}

# --- Llama 2 ---

layer Attention(x: [N, T, D], cosines: [N, T, R], sines: [N, T, R]; heads: int) -> (y: [N, T, D]) {
    """Causal self-attention with rotary positions."""
    q = RotaryEmbedding(Linear(x, out=D, use_bias=false), cosines, sines; heads)
    k = RotaryEmbedding(Linear(x, out=D, use_bias=false), cosines, sines; heads)
    v = Linear(x, out=D, use_bias=false)
    y = Linear(ScaledDotProductAttention(q, k, v; heads, causal=true), out=D, use_bias=false)
}

layer Decoder(words: [N, T, D], seen: [N, P, D]; layers: int, heads: int, hidden: int, eps: float)
    -> (y: [N, T, D]) {
    """
    The patches stand between the first token of the text and the rest of it, so the last patch
    takes the place of the first token when the next one is scored.
    """
    x = Concat(words[:, 0:1], seen, words[:, 1:end], axis=1)
    (cosines, sines) = RotaryCache(Expand(arange(P + T, step=1.0), [N, P + T]); dim=D / heads)
    for _ in 0:layers {
        x = x + Attention(RMSNorm(x; eps), cosines, sines; heads)
        x = x + GatedMLP(RMSNorm(x; eps); hidden)
    }
    y = RMSNorm(x; eps)[:, P:end]
}

# --- models ---

model OpenVLA(image: [N, 3, H, W], @dtype(:int64) tokens: [N, T]; H: int = 224, W: int = 224,
              vocab: int = 32064, dim: int = 4096, layers: int = 32, heads: int = 32,
              hidden: int = 11008, eps: float = 1e-6, patch: int = 14,
              dino: (int, int, int, int) = (1024, 23, 16, 4096),
              siglip: (int, int, int, int) = (1152, 26, 16, 4304)) -> (logits: [N, T, vocab]) {
    """
    OpenVLA 7B as in training: `logits[:, t]` scores the token after `tokens[:, t]`. The image has
    the colors 0..1. The first token must be the start of the text.
    """
    param words: [vocab, dim]
    seen = Look(image; dim, patch, dino, siglip)
    y = Decoder(Gather(words, tokens), seen; layers, heads, hidden, eps)
    logits = Linear(y, out=vocab, use_bias=false)
}

model OpenVLAPolicy(image: [N, 3, H, W], @dtype(:int64) prompt: [N, T], low: [A], high: [A],
                    scaled: [A]; H: int = 224, W: int = 224, A: int = 7, bins: int = 256,
                    text_vocab: int = 32000, vocab: int = 32064, dim: int = 4096, layers: int = 32,
                    heads: int = 32, hidden: int = 11008, eps: float = 1e-6, patch: int = 14,
                    dino: (int, int, int, int) = (1024, 23, 16, 4096),
                    siglip: (int, int, int, int) = (1152, 26, 16, 4304))
    -> (action: [N, A], tokens: [N, A]) {
    """
    The robot policy: writes `A` tokens, the most probable one each time, and reads them as numbers.
    The last tokens of the text vocabulary stand for the `bins` steps from -1 to 1, in reverse.
    `low` and `high` are the 1st and 99th percentile of the robot's actions in training; where
    `scaled` is 0 (the gripper) the number stays as it is.
    """
    param words: [vocab, dim]
    let decoder = Decoder(; layers, heads, hidden, eps)
    let head = Linear(; out=vocab, use_bias=false)
    seen = Look(image; dim, patch, dino, siglip)
    text = Concat(prompt, Expand(arange(1), [N, A]), axis=1)
    scan step in arange(A) {
        # the causal decoder reads everything again instead of keeping its keys and values
        y = Gather(decoder(Gather(words, text), seen), step + (T - 1), axis=1)
        token = Unsqueeze(ArgMax(head(y); axis=-1), axis=1)
        text = Where(arange(T + A) .== step + T, token, text)
    }
    tokens = text[:, T:end]
    bin = min(max(text_vocab - 1 - tokens, 0), bins - 2)
    number = Gather((arange(bins - 1, step=1.0) + 0.5) * (2.0 / (bins - 1)) - 1.0, bin)
    wide = (number + 1.0) * 0.5 .* (high - low) .+ low
    action = Where(scaled .> 0.5, wide, number)
}
```

- **Fidelity:** faithful to the released model: `OpenVLA` gives the scores of all tokens as in
  training, `OpenVLAPolicy` a movement in the units of the robot. Left out: the tokenizer, scaling
  the image to 224x224, padding for texts of different length and the last blocks and pooling heads
  of the two encoders, which the released file contains but nothing uses.
- **Checked:** against the encoders of `timm`, the released projector and the Llama of Transformers.
  With the released weights, a photo and an instruction, the scores agree within 2e-4 for values up
  to 20, the 7 tokens are equal and the movement agrees within 6e-8. With random weights at a small
  size the scores agree within 8e-7.
- **Scores:** `logits[:, 0]`, for the second token of the text, comes from the last patch, since the
  patches follow the start token.
- **Norm constant:** the released model runs with `eps=1e-6`, the default of its library, while
  Llama 2 was trained with 1e-5.
- **Reading everything again:** `OpenVLAPolicy` keeps no keys and values between the seven tokens,
  which changes the time but not the result.
- **Parameters:** 7,498,156,704. The released file has 7,541,237,184, the difference are the unused
  parts of the image encoders.
- **Std ops:** `MultiHeadAttention`, `LayerNorm`, `MLP`, `Conv`, `Rearrange`, `Concat`, `Expand`,
  `const`, `GELU`, `Linear`, `RotaryEmbedding`, `ScaledDotProductAttention`, `RotaryCache`,
  `arange`, `RMSNorm`, `GatedMLP`, `Gather`, `Unsqueeze`, `ArgMax`, `Where`, `min`, `max`.
- **Local layers:** `VisionBlock`, `VisionEncoder`, `Look`, `Attention`, `Decoder`.
- **ONNX:** exports with `sinnd-onnx`, 1,538 nodes for `OpenVLA` and 1,005 for `OpenVLAPolicy`; the
  weights need `--external-data`.

## References

- **Paper:** Moo Jin Kim, Karl Pertsch, Siddharth Karamcheti, Ted Xiao, Ashwin Balakrishna, Suraj
  Nair, Rafael Rafailov, Ethan Foster, Grace Lam, Pannag Sanketi, Quan Vuong, Thomas Kollar,
  Benjamin Burchfiel, Russ Tedrake, Dorsa Sadigh, Sergey Levine, Percy Liang, Chelsea Finn,
  "OpenVLA: An Open-Source Vision-Language-Action Model", CoRL 2024.
  <https://arxiv.org/abs/2406.09246>
- **Code:** <https://github.com/openvla/openvla>
- **Reference implementation:** <https://huggingface.co/openvla/openvla-7b>
- **Further reading:** Anthony Brohan et al., "RT-2: Vision-Language-Action Models Transfer Web
  Knowledge to Robotic Control", 2023, <https://arxiv.org/abs/2307.15818>; Siddharth Karamcheti et
  al., "Prismatic VLMs: Investigating the Design Space of Visually-Conditioned Language Models",
  ICML 2024, <https://arxiv.org/abs/2402.07865>; Open X-Embodiment Collaboration, "Open
  X-Embodiment: Robotic Learning Datasets and RT-X Models", 2023,
  <https://arxiv.org/abs/2310.08864>; Moo Jin Kim, Chelsea Finn, Percy Liang, "Fine-Tuning
  Vision-Language-Action Models: Optimizing Speed and Success", RSS 2025,
  <https://arxiv.org/abs/2502.19645>
