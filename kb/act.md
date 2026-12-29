---
name: ACT
aliases: [Action Chunking with Transformers, ALOHA]
authors: [Tony Z. Zhao, Vikash Kumar, Sergey Levine, Chelsea Finn]
organization: [Stanford University, UC Berkeley, Meta]
published: 2023-04-23
venue: RSS 2023
field: robotics
tags: [imitation-learning, action-chunking, temporal-ensembling, cvae, transformer, detr, resnet, bimanual, robot-manipulation]
parameters:
  At work: 34.2M
  With the style encoder: 51.6M
  Official code, with unused layers: 83.9M
license: MIT
sinnd: faithful
---

# ACT

ACT teaches two cheap robot arms to do fine work, such as slotting in a battery, from ten minutes of
demonstrations. A transformer looks through the cameras and predicts the next 100 positions of all
joints at once.

## Purpose and applications

When a policy copies demonstrations one step at a time, small errors add up until it is in a
situation that nobody has shown. At 50 steps per second this happens quickly. People also pause,
which a policy without memory cannot tell from the end of a task.

ACT predicts long stretches instead, so there are a hundred times fewer decisions in which errors
can grow. It was published together with ALOHA, a pair of teleoperated arms for less than $20,000,
and became the usual starting point for learning with such robots.

## Key innovations

- **Action chunking**: the policy predicts the next 100 target positions in one pass. In simulation
  this raised the success from 1% to 44%.
- **Temporal ensembling**: asked again at every step, the policy has up to 100 opinions about the
  present one. Their weighted mean gives smooth movements.
- **A variable for style**: people do the same thing differently. In training a second encoder sees
  the demonstration and describes its style in 32 numbers, as in a
  [variational autoencoder](vae.md). At work the style is 0.
- **DETR for actions**: a decoder with one learned query per step of the plan reads the encoded
  cameras, as [DETR](detr.md) finds objects.

## Architecture

Reference variant: the policy for the real robot with 4 cameras and 14 joints.

| Stage | Operation | Output shape |
|---|---|---|
| Input | images of 4 cameras, joints of both arms | `[N, 4, 3, 480, 640]`, `[N, 14]` |
| Image encoder | the same ResNet-18 for every camera, convolution of size 1 | `[N, 1200, 512]` |
| Tokens | style and joints in front | `[N, 1202, 512]` |
| Encoder | 4 layers with 8 heads and 3,200 hidden units | `[N, 1202, 512]` |
| Decoder | 100 queries, 1 layer | `[N, 100, 512]` |
| Plan | linear | `[N, 100, 14]` |

As in DETR the norm comes after each part, and waves for row and column are added to queries and
keys. The cameras stand side by side in one wide map, but each has the same places, so only the
content tells them apart.

**Style encoder:** in training a further transformer of 4 layers reads a learned token, the joints
and the 100 demonstrated actions. The first token gives mean and variance of the style. The loss is
the absolute error of the plan plus 10 times the divergence of the style from a standard normal
distribution.

## Features

- **Input:** any number of cameras and the current joints; no history.
- **Output:** 100 target positions, 2 seconds at 50 Hz.
- **Speed:** about 0.01 s per plan on an RTX 2080 Ti.
- **Deterministic:** with style 0 the same input gives the same plan.
- **Checkpoints:** none by the authors; LeRobot has some for the simulated tasks.

## Compute and data

- **Training data:** 50 demonstrations per task, 100 for threading velcro; 10 to 20 minutes of
  recordings.
- **Training:** about 5 hours per task on one RTX 2080 Ti.
- **Simulation**, success with scripted / human demonstrations: cube transfer 86% / 50%, insertion
  32% / 20%. The best earlier method reaches 27% / 1% and 3% / 0%.
- **Real robot**, 25 trials each: opening a bag 88%, slotting a battery 96%, opening a cup 84%,
  putting on a shoe 92%, taping 64%, threading velcro 20%.
- **Without the style variable**, success with human demonstrations falls by 33.3 points, with
  scripted ones by 1 point.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| With one camera | 2023 | the simulated tasks have only the view from above | — |
| Diffusion Policy | 2023 | draws the plan by denoising | [Diffusion Policy](diffusion-policy.md) |
| Mobile ALOHA | 2024 | the arms on wheels, 16 values per action; trained together with recordings of the fixed robot | — |
| ACT in LeRobot | 2024 | one decoder layer from the start; any number of joints and cameras | — |

## Lineage

- **Predecessors:** [DETR](detr.md), [VAE](vae.md), [ResNet](resnet.md), behavior cloning.
- **Successors:** Mobile ALOHA; chunks of actions are common since then, as in [π0](pi0.md).

## Strengths and weaknesses

### Strengths

- Precise and smooth work from few demonstrations.
- Cheap to train and fast.
- One pass per plan.
- Works on cheap robots without calibration.

### Weaknesses

- One policy per task, without language.
- During a chunk it does not react, unless it is asked again at every step.
- Weak where the cameras show little contrast, as with the velcro.
- With style 0 it always shows the average behavior.

## SiNND

```sinnd
import std.nn

# --- parts ---

layer ResidualBlock(x: [N, C, H, W]; out: int, stride: int = 1) -> (y: [N, out, _, _]) {
    """Block of ResNet-18. Mean and variance of the batch norm stay those of ImageNet."""
    y = ReLU(BatchNorm(Conv(x; out, kernel=3, stride, pad=1, use_bias=false)))
    y = BatchNorm(Conv(y; out, kernel=3, pad=:same, use_bias=false))
    if stride > 1 {
        x = BatchNorm(Conv(x; out, kernel=1, stride, use_bias=false))
    }
    y = ReLU(y + x)
}

layer ResNet18(x: [N, 3, H, W]) -> (y: [N, 512, _, _]) {
    """A map 32 times smaller than the image."""
    x = ReLU(BatchNorm(Conv(x, out=64, kernel=7, stride=2, pad=3, use_bias=false)))
    x = MaxPool(x, kernel=3, stride=2, pad=1)
    for i in 0:4 {
        x = ResidualBlock(x; out=64 * 2^i, stride=ifelse(i > 0, 2, 1))
        x = ResidualBlock(x; out=64 * 2^i)
    }
    y = x
}

layer Places(; rows: int, cols: int, dim: int) -> (places: [rows, cols, dim]) {
    """Waves for the row and the column of a place, both counted from 1 and scaled to 2 pi."""
    let turn = 6.283185307179586
    down = (arange(rows, step=1.0) + 1.0) * (turn / (rows + 1e-6))
    across = (arange(cols, step=1.0) + 1.0) * (turn / (cols + 1e-6))
    down = SinusoidalPositions(down; dim=dim ÷ 2, order=:interleaved)
    across = SinusoidalPositions(across; dim=dim ÷ 2, order=:interleaved)
    places = Concat(Expand(Unsqueeze(down, axis=1), [rows, cols, dim ÷ 2]),
                    Expand(across, [rows, cols, dim ÷ 2]), axis=2)
}

layer Attend(x: [N, T, D], x_places, source: [N, S, D], source_places, mask = nothing; heads: int)
    -> (y: [N, T, D]) {
    """Attention of DETR: the places are added to queries and keys, but not to the values."""
    q = Linear(x .+ x_places, out=D)
    k = Linear(source .+ source_places, out=D)
    v = Linear(source, out=D)
    y = Linear(ScaledDotProductAttention(q, k, v, mask; heads), out=D)
}

layer EncoderLayer(x: [N, S, D], places, mask = nothing; heads: int, hidden: int)
    -> (y: [N, S, D]) {
    """Self-attention and a feed-forward network, each followed by a layer norm."""
    x = LayerNorm(x + Attend(x, places, x, places, mask; heads))
    y = LayerNorm(x + MLP(x; hidden, act=ReLU))
}

layer DecoderLayer(x: [N, T, D], queries, memory: [N, S, D], places; heads: int, hidden: int)
    -> (y: [N, T, D]) {
    """The steps of the plan look at each other, then at the encoded observation."""
    x = LayerNorm(x + Attend(x, queries, x, queries; heads))
    x = LayerNorm(x + Attend(x, queries, memory, places; heads))
    y = LayerNorm(x + MLP(x; hidden, act=ReLU))
}

layer Policy(images: [N, K, 3, H, W], joints: [N, J], z: [N, Z]; chunk: int, dim: int, heads: int,
             hidden: int, encoder_layers: int, decoder_layers: int)
    -> (plan: [N, chunk, J], padding: [N, chunk]) {
    """
    From the images of `K` cameras (0..1), the joints and the style `z` to a plan. The images stand
    side by side, so all cameras get the same places.
    """
    param queries: [chunk, dim]
    param own_places: [2, dim]
    let rows = H ÷ 32
    let cols = W ÷ 32
    colors = Rearrange(images, [N, K, C, H, W], [(N, K), H, W, C])
    colors = (colors .- const((0.485, 0.456, 0.406))) ./ const((0.229, 0.224, 0.225))
    maps = ResNet18(Rearrange(colors, [B, H, W, C], [B, C, H, W]))
    maps = Conv(maps, out=dim, kernel=1)
    seen = Rearrange(maps, [(N, K), D, Y, X], [N, (K, Y, X), D])
    grid = Expand(Unsqueeze(Places(; rows, cols, dim)(), axis=0), [K, rows, cols, dim])
    places = Concat(own_places, Reshape(grid, [K * rows * cols, dim]), axis=0)
    own = Stack(Linear(z, out=dim), Linear(joints, out=dim), axis=1)
    memory = Concat(own, seen, axis=1)
    for _ in 0:encoder_layers {
        memory = EncoderLayer(memory, places; heads, hidden)
    }
    x = zeros([N, chunk, dim])
    for _ in 0:decoder_layers {
        x = DecoderLayer(x, queries, memory, places; heads, hidden)
    }
    x = LayerNorm(x)
    plan = Linear(x, out=J)
    padding = Squeeze(Linear(x, out=1), axis=2)
}

layer StyleEncoder(joints: [N, J], actions: [N, T, J], @dtype(:float32) padded: [N, T]; dim: int,
                   heads: int, hidden: int, layers: int, style: int)
    -> (mean: [N, style], log_var: [N, style]) {
    """What is special about the way a person did it. Only the first token is read at the end."""
    param first: [dim]
    own = Expand(first, [N, 1, dim])
    x = Concat(own, Unsqueeze(Linear(joints, out=dim), axis=1), Linear(actions, out=dim), axis=1)
    places = SinusoidalPositions(arange(T + 2, step=1.0); dim, order=:interleaved)
    hide = Concat(zeros([N, 2]), padded * -1e9, axis=1)
    mask = Expand(Unsqueeze(Unsqueeze(hide, axis=1), axis=1), [N, 1, T + 2, T + 2])
    for _ in 0:layers {
        x = EncoderLayer(x, places, mask; heads, hidden)
    }
    (mean, log_var) = Split(Linear(x[:, 0], out=2style), (style, style), axis=1)
}

# --- models ---

model ACT(images: [N, K, 3, H, W], joints: [N, J]; K: int = 4, H: int = 480, W: int = 640,
          J: int = 14, chunk: int = 100, dim: int = 512, heads: int = 8, hidden: int = 3200,
          encoder_layers: int = 4, decoder_layers: int = 1, style: int = 32)
    -> (plan: [N, chunk, J], padding: [N, chunk]) {
    """
    The policy at work: the next `chunk` positions of all joints in one pass, with the style set to
    0, the mean of all demonstrations. Joints and plan are normalized with the mean and deviation
    of the data. `padding` guesses which steps lie behind the end; nothing uses it.
    """
    (plan, padding) = Policy(images, joints, zeros([N, style]); chunk, dim, heads, hidden,
                             encoder_layers, decoder_layers)
}

model ACTEnsemble(plans: [T, chunk, J]; T: int = 100, chunk: int = 100, J: int = 14,
                  decay: float = 0.01) -> (action: [J]) {
    """
    Temporal ensembling: `plans` are those made at the last `T` steps, the oldest first, and each
    holds an opinion on the present step. Older opinions count a little more.
    """
    assert T <= chunk, "older plans say nothing about the present step"
    oldest = arange(T)
    now = Rearrange(plans, [T, C, J], [(T, C), J])
    now = Gather(now, oldest * chunk + (T - 1 - oldest))
    weights = Softmax(arange(T, step=1.0) * -decay)
    action = weights * now
}

model ACTTraining(images: [N, K, 3, H, W], joints: [N, J], actions: [N, chunk, J],
                  @dtype(:float32) padded: [N, chunk]; K: int = 4, H: int = 480, W: int = 640,
                  J: int = 14, chunk: int = 100, dim: int = 512, heads: int = 8, hidden: int = 3200,
                  encoder_layers: int = 4, decoder_layers: int = 1, style: int = 32,
                  kl_weight: float = 10.0)
    -> (loss: [], plan: [N, chunk, J], mean: [N, style], log_var: [N, style]) {
    """
    Training as a conditional VAE: a second encoder turns the demonstrated `actions` into the style
    `z`, which the policy may use. `padded` is 1 for steps behind the end of the demonstration.
    """
    (mean, log_var) = StyleEncoder(joints, actions, padded; dim, heads, hidden,
                                   layers=encoder_layers, style)
    z = mean + exp(0.5 * log_var) .* random_normal_like(mean)
    (plan, _) = Policy(images, joints, z; chunk, dim, heads, hidden, encoder_layers,
                       decoder_layers)
    distance = Mean(abs(plan - actions) .* Unsqueeze(1.0 - padded, axis=2))
    kl = Mean(Sum(-0.5 * (1.0 + log_var - mean .* mean - exp(log_var)), axes=1))
    loss = distance + kl_weight * kl
}
```

- **Fidelity:** faithful to the released code: `ACT` is the policy at work, `ACTEnsemble` the
  temporal ensembling, `ACTTraining` the training with the style encoder and the loss. Left out:
  dropout.
- **One decoder layer:** paper and code name 7. The code builds them, but passes on the result of
  the first one only, so the other six are neither trained nor used. LeRobot therefore has a single
  one, as here.
- **Checked:** against a transcription of the official code with the weights that LeRobot trained
  for the cube transfer: plans agree within 2e-6 for one and four cameras and two image sizes,
  `ACTTraining` with style, mean, variance and loss within 2e-6. `padding` was compared with random
  weights, since LeRobot has no such output.
- **Played:** through the export, these weights solved the simulated cube transfer in 32 of 48
  episodes (seeds 1,000 to 1,047), planning anew every 100 steps. LeRobot reports 36 for the same
  seeds, and 83% over 500 episodes. The outcome is the same in 44 of the 48; our run used a newer
  version of the simulator MuJoCo.
- **Input:** images in 0..1, joints and plan normalized with mean and deviation of the data.
  `BatchNorm` keeps the values of ImageNet, also in training.
- **Parameters:** 34,242,255 at work, 51,623,695 with the style encoder; without the 513 of
  `padding` this is the size of LeRobot's model. The six unused layers of the official code add
  32.3M; the paper says 80M.
- **Std ops:** `ReLU`, `BatchNorm`, `Conv`, `MaxPool`, `arange`, `SinusoidalPositions`, `Concat`,
  `Expand`, `Unsqueeze`, `Linear`, `ScaledDotProductAttention`, `LayerNorm`, `MLP`, `Rearrange`,
  `const`, `Reshape`, `Stack`, `zeros`, `Squeeze`, `Split`, `Gather`, `Softmax`, `exp`,
  `random_normal_like`, `Mean`, `abs`, `Sum`.
- **Local layers:** `ResidualBlock`, `ResNet18`, `Places`, `Attend`, `EncoderLayer`, `DecoderLayer`,
  `Policy`, `StyleEncoder`.
- **ONNX:** exports with `sinnd-onnx`, 263 nodes for `ACT`, 19 for `ACTEnsemble` and 401 for
  `ACTTraining`.

## References

- **Paper:** Tony Z. Zhao, Vikash Kumar, Sergey Levine, Chelsea Finn, "Learning Fine-Grained
  Bimanual Manipulation with Low-Cost Hardware", RSS 2023. <https://arxiv.org/abs/2304.13705>
- **Code:** <https://github.com/tonyzhaozh/act>
- **Reference implementation:** <https://github.com/huggingface/lerobot>, weights
  <https://huggingface.co/lerobot/act_aloha_sim_transfer_cube_human>
- **Further reading:** Zipeng Fu, Tony Z. Zhao, Chelsea Finn, "Mobile ALOHA: Learning Bimanual
  Mobile Manipulation with Low-Cost Whole-Body Teleoperation", 2024,
  <https://arxiv.org/abs/2401.02117>
