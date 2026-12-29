---
name: π0
aliases: [pi0, pi-zero, π0.5]
authors: [Kevin Black, Noah Brown, Danny Driess, Adnan Esmail, Michael Equi, et al.]
organization: [Physical Intelligence]
published: 2024-10-31
venue: RSS 2025
field: robotics
fields: [multimodal]
tags: [vision-language-action, flow-matching, transformer, action-expert, paligemma, gemma, siglip, action-chunking, robot-manipulation, open-weights]
parameters:
  π0: 3.3B
  π0.5: 3.4B
license: Apache-2.0 (code), Gemma terms of use (weights)
sinnd: faithful
---

# π0

π0 joins a vision-language model with a second, smaller network for movement. The large one looks
and reads once, the small one then turns noise into a plan of 50 actions within ten quick steps. It
folds laundry from a dryer and clears tables.

## Purpose and applications

Models such as [OpenVLA](openvla.md) write movements as words, one number at a time. That is slow
and coarse, so they cannot do quick, precise work. Policies such as [ACT](act.md) and
[Diffusion Policy](diffusion-policy.md) can, but learn one task and do not know the world.

π0 has both: the knowledge of a pretrained vision-language model and continuous plans for up to 50
steps per second. The same model controls seven kinds of robots with one or two arms, some on
wheels. The weights are open since 2025 and are a common start for learning new tasks.

## Key innovations

- **An expert for actions**: tokens of images and text pass through the weights of the
  vision-language model, tokens of state and actions through a network of 300M parameters. The two
  meet only in attention, where the actions read what the large model has computed.
- **Flow matching for plans**: the model learns the direction from noise to the demonstrated plan
  and follows it in 10 equal steps. Plans that are still mostly noise are trained more often than
  nearly finished ones.
- **Look once**: keys and values of images and text are kept, so each of the ten steps runs only the
  small network.
- **Broad training, then practice**: first 10,000 hours with many robots and tasks, then selected
  recordings of the task at hand.

## Architecture

Reference variant: the released π0 with 3 cameras.

| Stage | Operation | Output shape |
|---|---|---|
| Images | SigLIP SO400M, 27 blocks, linear layer | `[N, 768, 2048]` |
| Text | the instruction, up to 48 tokens | `[N, 48, 2048]` |
| Large model | Gemma 2B, 18 layers, all tokens see each other; keys and values are kept | 18 times `[N, 816, 256]` |
| State | linear | `[N, 1, 1024]` |
| Actions | noisy plan joined with waves of the time, 2 linear layers | `[N, 50, 1024]` |
| Expert | 18 layers of width 1,024 that also read the kept keys and values | `[N, 51, 1024]` |
| Direction | linear | `[N, 50, 32]` |

The last three rows run ten times. All layers have 8 heads that share one key and value. The state
sees images, text and itself; the actions see everything.

**π0.5** writes the state into the text, as numbers from 0 to 255. The time no longer enters with
the actions: it sets scale and shift of every norm in the expert, and a gate behind every part.

## Features

- **Input:** up to 3 images, an instruction and the joints of the robot; missing cameras are masked.
- **Output:** 50 steps with up to 32 numbers each, filled with zeros for simpler robots.
- **Speed:** 73 ms per plan on an RTX 4090. Robots at 50 Hz carry out 25 steps before the next plan.
- **Checkpoints:** π0, π0-FAST and π0.5, also adapted to ALOHA, DROID and LIBERO.
- **Adaptation:** from 22.5 GB of GPU memory with LoRA.

## Compute and data

- **Training data:** 903 million own steps from 68 tasks plus open recordings, over 10,000 hours
  together. π0.5 adds about 400 hours in real homes, images with text, and steps towards a goal in
  words.
- **Training:** 700,000 steps for the base model.
- **Laundry, tables, boxes:** clears tables and folds clothes over many minutes; the paper reports
  scores per task and beats OpenVLA and Octo in all its comparisons.
- **π0.5** cleans kitchens and bedrooms in homes it has never seen.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| π0-small | 2024 | 470M parameters, without the vision-language model, for comparison | — |
| π0-FAST | 2025 | writes compressed plans as tokens instead of flow matching | — |
| π0.5 | 2025 | state as text, time in the norms, trained with much more varied data; the second model of the block | — |
| GR00T N1 | 2025 | from NVIDIA, for humanoid robots; a diffusion transformer reads the 12th layer of the vision-language model through cross-attention and draws 16 actions in 4 steps; 2.2B parameters | — |

## Lineage

- **Predecessors:** PaliGemma ([Gemma](gemma.md) and SigLIP), [Transfusion](transfusion.md),
  [ACT](act.md), [Diffusion Policy](diffusion-policy.md), RT-2, [OpenVLA](openvla.md).
- **Successors:** π0-FAST, π0.5; GR00T N1 takes over its flow matching.

## Strengths and weaknesses

### Strengths

- Fast and precise enough for soft and small things.
- One model for many robots and tasks.
- New simple tasks need about 5 hours of recordings.
- Weights and code are open.

### Weaknesses

- The hardest tasks need 100 hours of recordings or more.
- The training data is closed.
- Needs a strong GPU near the robot.
- It carries out a plan without looking; averaging overlapping plans, as ACT does, made it worse.

## SiNND

```sinnd
import std.nn

# --- PaliGemma: images and text ---

layer VisionEncoder(images: [N, K, 3, H, W]; patch: int, width: int, layers: int, heads: int,
                    hidden: int, dim: int) -> (y: [N, K * (H / patch) * (W / patch), dim]) {
    """SigLIP reads every image on its own; a linear layer turns each patch into a token."""
    param places: [(H / patch) * (W / patch), width]
    x = Rearrange(images, [N, K, C, H, W], [(N, K), C, H, W])
    x = Conv(x, out=width, kernel=patch, stride=patch)
    x = Rearrange(x, [B, D, Y, X], [B, (Y, X), D]) .+ places
    for _ in 0:layers {
        x = x + MultiHeadAttention(LayerNorm(x; eps=1e-6); heads)
        x = x + MLP(LayerNorm(x; eps=1e-6); hidden, act=GELU(; approximate=:tanh))
    }
    x = Linear(LayerNorm(x; eps=1e-6), out=dim)
    y = Rearrange(x, [(N, K), L, V], [N, (K, L), V])
}

layer Project(x: [N, T, D], cosines: [N, T, R], sines: [N, T, R]; heads: int)
    -> (q: [N, T, heads * 2R], k: [N, T, 2R], v: [N, T, 2R]) {
    """Queries of all heads, and the one key and value that they share, with rotary positions."""
    q = RotaryEmbedding(Linear(x, out=heads * 2R, use_bias=false), cosines, sines; heads)
    k = RotaryEmbedding(Linear(x, out=2R, use_bias=false), cosines, sines; heads=1)
    v = Linear(x, out=2R, use_bias=false)
}

layer FeedForward(x: [N, T, D]; hidden: int) -> (y: [N, T, D]) {
    """The gated network of Gemma."""
    y = GatedMLP(x; hidden, act=GELU(; approximate=:tanh))
}

layer Reader(x: [N, P, D], known: [N, P]; layers: int, heads: int, head_dim: int, hidden: int)
    -> (keys: [layers, N, P, head_dim], values: [layers, N, P, head_dim]) {
    """
    Gemma reads images and text once; every token sees all others. Only the keys and values of its
    layers are kept, so the last layer needs no output.
    """
    (cosines, sines) = RotaryCache(CumSum(known, axis=1) - 1.0; dim=head_dim)
    hide = Unsqueeze(Unsqueeze(Where(known .> 0.5, 0.0, -1e9), axis=1), axis=1)
    mask = Expand(hide, [N, 1, P, P])
    (keys, values) = for i in 0:layers {
        (q, k, v) = Project(RMSNorm(x; eps=1e-6), cosines, sines; heads)
        yield (k, v)
        if i < layers - 1 {
            seen = ScaledDotProductAttention(q, k, v, mask; heads, kv_heads=1)
            x = x + Linear(seen, out=D, use_bias=false)
            x = x + FeedForward(RMSNorm(x; eps=1e-6); hidden)
        }
    }
    keys = Stack(keys..., axis=0)
    values = Stack(values..., axis=0)
}

# --- the action expert ---

layer AdaptiveNorm(x: [N, T, D], time: [N, C]) -> (y: [N, T, D], gate: [N, 1, D]) {
    """RMSNorm whose scale and shift, and a gate for what follows, come from the time (pi0.5)."""
    (scale, shift, gate) = Split(Unsqueeze(Linear(time, out=3D), axis=1), (D, D, D), axis=2)
    y = x ./ sqrt(Mean(x .* x, axes=-1, keepdims=true) + 1e-6) .* (1.0 + scale) .+ shift
}

layer Attend(x: [N, S, D], cosines: [N, S, R], sines: [N, S, R], keys: [N, P, E], values: [N, P, E],
             mask: [N, 1, S, P + S]; heads: int) -> (y: [N, S, D]) {
    """The tokens look at what the large model kept and at each other."""
    (q, k, v) = Project(x, cosines, sines; heads)
    y = ScaledDotProductAttention(q, Concat(keys, k, axis=1), Concat(values, v, axis=1), mask;
                                  heads, kv_heads=1)
    y = Linear(y, out=D, use_bias=false)
}

layer Expert(x: [N, S, D], keys: [M, N, P, E], values: [M, N, P, E], known: [N, P],
             time = nothing; heads: int, hidden: int) -> (y: [N, S, D]) {
    """
    A smaller Gemma with its own weights. In every layer its tokens see each other and what the
    large one kept there. Without `time`, the first token is the state, which sees no actions.
    """
    (cosines, sines) = RotaryCache(Sum(known, axes=1, keepdims=true) .+ arange(S, step=1.0); dim=E)
    hide = Unsqueeze(Unsqueeze(Where(known .> 0.5, 0.0, -1e9), axis=1), axis=1)
    if isnothing(time) {
        actions = And(Unsqueeze(arange(S), axis=1) .== 0, arange(S) .> 0)
        own = Where(actions, -1e9, 0.0)
    } else {
        own = zeros([S, S])
    }
    mask = Concat(Expand(hide, [N, 1, S, P]), Expand(own, [N, 1, S, S]), axis=3)
    for i in 0:M {
        if isnothing(time) {
            h = RMSNorm(x; eps=1e-6)
            x = x + Attend(h, cosines, sines, keys[i], values[i], mask; heads)
            x = x + FeedForward(RMSNorm(x; eps=1e-6); hidden)
        } else {
            (h, gate) = AdaptiveNorm(x, time)
            x = x + gate .* Attend(h, cosines, sines, keys[i], values[i], mask; heads)
            (h, gate) = AdaptiveNorm(x, time)
            x = x + gate .* FeedForward(h; hidden)
        }
    }
    if isnothing(time) {
        y = RMSNorm(x; eps=1e-6)
    } else {
        (y, _) = AdaptiveNorm(x, time)
    }
}

layer TimeWaves(t: [N]; dim: int) -> (y: [N, dim]) {
    """Sines and cosines of the time in 0..1 with periods from 0.004 to 4."""
    let half = dim ÷ 2
    let speeds = for i in 0:half {
        yield 6.283185307179586 / (0.004 * 1000.0^(1.0 * i / (half - 1)))
    }
    angles = Unsqueeze(t, axis=1) .* const(speeds)
    y = Concat(sin(angles), cos(angles), axis=1)
}

layer See(images: [N, K, 3, H, W], present: [N, K], @dtype(:int64) text: [N, L], said: [N, L];
          vocab: int, dim: int, layers: int, heads: int, head_dim: int, hidden: int, patch: int,
          vision_dim: int, vision_layers: int, vision_heads: int, vision_hidden: int)
    -> (keys: [layers, N, K * (H / patch) * (W / patch) + L, head_dim],
        values: [layers, N, K * (H / patch) * (W / patch) + L, head_dim],
        known: [N, K * (H / patch) * (W / patch) + L]) {
    """All that does not change while the actions are found: the images, then the text."""
    let each = (H / patch) * (W / patch)
    seen = VisionEncoder(images; patch, width=vision_dim, layers=vision_layers, heads=vision_heads,
                         hidden=vision_hidden, dim)
    words = Embedding(text; num=vocab, dim) * sqrt(1.0 * dim)
    there = Rearrange(Expand(Unsqueeze(present, axis=2), [N, K, each]), [N, K, E], [N, (K, E)])
    known = Concat(there, said, axis=1)
    (keys, values) = Reader(Concat(seen, words, axis=1), known; layers, heads, head_dim, hidden)
}

# --- models ---

model Pi0(images: [N, K, 3, H, W], present: [N, K], @dtype(:int64) text: [N, L], said: [N, L],
          joints: [N, A]; K: int = 3, H: int = 224, W: int = 224, L: int = 48, A: int = 32,
          horizon: int = 50, steps: int = 10, vocab: int = 257152, dim: int = 2048,
          hidden: int = 16384, expert_dim: int = 1024, expert_hidden: int = 4096, layers: int = 18,
          heads: int = 8, head_dim: int = 256, patch: int = 14, vision_dim: int = 1152,
          vision_layers: int = 27, vision_heads: int = 16, vision_hidden: int = 4304)
    -> (actions: [N, horizon, A]) {
    """
    From up to `K` images (-1..1), the text of the task and the joints of the robot to `horizon`
    actions. `present` and `said` are 0 for missing cameras and padding. Joints and actions are
    normalized and filled up to `A` numbers. The actions start as noise at time 1 and flow in
    `steps` equal steps to time 0.
    """
    (keys, values, known) = See(images, present, text, said; vocab, dim, layers, heads, head_dim,
                                hidden, patch, vision_dim, vision_layers, vision_heads,
                                vision_hidden)
    own = Unsqueeze(Linear(joints, out=expert_dim), axis=1)
    x = random_normal_like(zeros([N, horizon, A]))
    scan i in arange(steps, step=1.0) {
        time = TimeWaves(Expand(1.0 - i / steps, [N]); dim=expert_dim)
        time = Expand(Unsqueeze(time, axis=1), [N, horizon, expert_dim])
        plan = Linear(Concat(Linear(x, out=expert_dim), time, axis=2), out=expert_dim)
        plan = Linear(SiLU(plan), out=expert_dim)
        y = Expert(Concat(own, plan, axis=1), keys, values, known; heads, hidden=expert_hidden)
        x = x - Linear(y[:, 1:end], out=A) / steps
    }
    actions = x
}

model Pi05(images: [N, K, 3, H, W], present: [N, K], @dtype(:int64) text: [N, L], said: [N, L];
           K: int = 3, H: int = 224, W: int = 224, L: int = 200, A: int = 32, horizon: int = 50,
           steps: int = 10, vocab: int = 257152, dim: int = 2048, hidden: int = 16384,
           expert_dim: int = 1024, expert_hidden: int = 4096, layers: int = 18, heads: int = 8,
           head_dim: int = 256, patch: int = 14, vision_dim: int = 1152, vision_layers: int = 27,
           vision_heads: int = 16, vision_hidden: int = 4304)
    -> (actions: [N, horizon, A]) {
    """
    The successor: the state is written into the text as numbers from 0 to 255, and the time steers
    the norms of the action expert instead of being mixed into the actions.
    """
    (keys, values, known) = See(images, present, text, said; vocab, dim, layers, heads, head_dim,
                                hidden, patch, vision_dim, vision_layers, vision_heads,
                                vision_hidden)
    x = random_normal_like(zeros([N, horizon, A]))
    scan i in arange(steps, step=1.0) {
        time = TimeWaves(Expand(1.0 - i / steps, [N]); dim=expert_dim)
        time = SiLU(Linear(SiLU(Linear(time, out=expert_dim)), out=expert_dim))
        y = Expert(Linear(x, out=expert_dim), keys, values, known, time; heads,
                   hidden=expert_hidden)
        x = x - Linear(y, out=A) / steps
    }
    actions = x
}
```

- **Fidelity:** faithful to the released code: `Pi0` and `Pi05` go from images and text to the plan.
  Left out: the tokenizer, scaling and padding the images, normalizing state and actions, and
  training.
- **Checked:** against the Transformers library. With the released weights for LIBERO the plan of 50
  steps agrees within 6e-6 after 10 steps, with two cameras of three. With random weights at a small
  size π0 agrees within 2e-5 for values up to 4, and π0.5 within 1e-3 of the largest value, or 3e-4
  when both use exact waves for the time.
- **Rounding:** the fastest wave of the time turns 250 times, and its angle has an error of about
  1e-4 in 32 bits. The released code computes the speeds of the waves in 32 bits as well, which
  moves them by up to 7e-5; here they are exact. This causes most of the difference for π0.5, where
  the time steers every norm.
- **Direction of time:** 1 is noise and 0 the plan, as in the code; the paper has it the other way
  round.
- **Parameters:** `Pi0` has 3,133,186,832 and `Pi05` 3,248,572,176. The paper counts 3.3B. The last
  layer of the large model only needs to give keys and values, so its output, its feed-forward
  network and the final norm are not in the block, 104.9M parameters.
- **Heads:** the paper says 18 heads for Gemma, the code has 8, as Gemma 2B does.
- **Std ops:** `Rearrange`, `Conv`, `MultiHeadAttention`, `LayerNorm`, `MLP`, `GELU`, `Linear`,
  `RotaryEmbedding`, `GatedMLP`, `RotaryCache`, `CumSum`, `Unsqueeze`, `Where`, `Expand`, `RMSNorm`,
  `ScaledDotProductAttention`, `Stack`, `Split`, `sqrt`, `Mean`, `Concat`, `Sum`, `arange`, `And`,
  `zeros`, `const`, `sin`, `cos`, `Embedding`, `random_normal_like`, `SiLU`.
- **Local layers:** `VisionEncoder`, `Project`, `FeedForward`, `Reader`, `AdaptiveNorm`, `Attend`,
  `Expert`, `TimeWaves`, `See`.
- **ONNX:** exports with `sinnd-onnx`, 865 nodes for `Pi0`; the weights need `--external-data`.

## References

- **Paper:** Kevin Black, Noah Brown, Danny Driess, Adnan Esmail, Michael Equi, Chelsea Finn,
  Niccolo Fusai, Lachy Groom, Karol Hausman, Brian Ichter, Szymon Jakubczak, Tim Jones, Liyiming Ke,
  Sergey Levine, Adrian Li-Bell, Mohith Mothukuri, Suraj Nair, Karl Pertsch, Lucy Xiaoyang Shi,
  James Tanner, Quan Vuong, Anna Walling, Haohuan Wang, Ury Zhilinsky, "π0: A Vision-Language-Action
  Flow Model for General Robot Control", RSS 2025. <https://arxiv.org/abs/2410.24164>
- **Paper:** Physical Intelligence, Kevin Black, Noah Brown et al., "π0.5: a Vision-Language-Action
  Model with Open-World Generalization", 2025. <https://arxiv.org/abs/2504.16054>
- **Code:** <https://github.com/Physical-Intelligence/openpi>
- **Reference implementation:** <https://huggingface.co/lerobot/pi0_base>,
  <https://huggingface.co/lerobot/pi0_libero_finetuned_v044>
- **Further reading:** Lucas Beyer et al., "PaliGemma: A versatile 3B VLM for transfer", 2024,
  <https://arxiv.org/abs/2407.07726>; Karl Pertsch et al., "FAST: Efficient Action Tokenization for
  Vision-Language-Action Models", 2025, <https://arxiv.org/abs/2501.09747>; NVIDIA, Johan Bjorck et
  al., "GR00T N1: An Open Foundation Model for Generalist Humanoid Robots", 2025,
  <https://arxiv.org/abs/2503.14734>
