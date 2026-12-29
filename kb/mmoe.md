---
name: Multi-gate Mixture-of-Experts
aliases: [MMoE, PLE, Progressive Layered Extraction, CGC]
authors: [Jiaqi Ma, Zhe Zhao, Xinyang Yi, Jilin Chen, Lichan Hong, et al.]
organization: [University of Michigan, Google]
published: 2018-07-19
venue: KDD 2018
field: recommendation
fields: [tabular]
tags: [multi-task-learning, moe, gating, mlp, recommender-system, ranking]
parameters:
  MMoE for artificial data (paper): 14.8K
  MMoE, census example: 24.1K
sinnd: faithful
---

# Multi-gate Mixture-of-Experts

Multi-gate Mixture-of-Experts (MMoE) solves several prediction tasks with one network. All tasks
share a set of small networks, the experts, and each task has a gate of its own that weighs them.
Tasks that have little in common can thus use different experts.

## Purpose and applications

A recommender rarely has only one goal. It should show films that people buy and that they like
afterwards, or videos that are clicked and watched to the end. One model for all goals is cheaper
than several and can learn more from the same data. The usual way is to share the lower layers and
give each task a small network on top. How well this works depends on how related the tasks are. If
they are not, they disturb each other and all get worse.

MMoE learns from the data how much the tasks should share. It was developed at Google and applied to
a large recommender there. Later models take it up or are measured against it, among them those of
Tencent, Kuaishou and Meta.

## Key innovations

- **One gate per task**: each gate is a softmax over a linear map of the input and weighs the
  experts for its task and for the example at hand. With a single gate for all tasks, the tasks
  could not choose differently.
- **Little overhead**: the experts are shared, so a further task only adds a gate and a small
  network.
- **Easier to train**: over 200 runs with other random starts and data, the results of the shared
  network vary much more, so it ends in bad solutions more often. A single gate only helps while the
  tasks are alike; MMoE stays stable when they are not.
- **Experts of one's own** (PLE, 2020): each task gets experts that only it can use, next to the
  shared ones. This avoids that one task gets better at the cost of another, which the authors call
  the seesaw effect. Several such levels are stacked.

## Architecture

Reference variant: a public example with the census data that the paper also uses. It predicts
whether people earn more than 50,000 dollars and whether they never married.

| Stage | Operation | Output shape |
|---|---|---|
| Input | numbers and one-hot categories | `[N, 499]` |
| Experts | 8 networks with one ReLU layer of 4 units | `[N, 8, 4]` |
| Gates | per task a softmax over the 8 experts | `[N, 8]` each |
| Mixture | weighted sum of the experts, per task | `[N, 4]` each |
| Towers | per task a ReLU layer with 8 units and a softmax over yes and no | `[N, 2]` |

For task `k` the mixture is `f_k(x) = Σ_i g_k(x)_i · e_i(x)`, with experts `e_i` and the gate
`g_k(x) = softmax(W_k x)`.

The paper gives sizes only for its artificial data: 100 inputs, 8 experts with one layer of 16 units
and a tower of 8 units per task. For the census data a tuner chose the sizes, with up to 2,048 units
per layer over all experts.

**PLE** has several levels. In each level, a task weighs its own and the shared experts, and one
more gate weighs all experts of the level for the shared part. The results are the inputs of the
next level, also of its gates. The last level needs no gate for the shared part. Tencent uses two
levels, experts of one layer and a network of 256, 128 and 64 units per task.

## Features

- **Input:** any feature vector, usually numbers and embeddings.
- **Output:** one result per task, for probabilities or numbers.
- **All experts run:** the gates only weigh them. This differs from the
  [sparse mixture of experts](sparse-mixture-of-experts.md), which skips most experts.
- **Cost:** the gates are tiny, so MMoE needs hardly more computing than a shared network.
- **Checkpoints and code:** none by the authors. DeepCTR and others implement MMoE and PLE.

## Compute and data

- **Data:** artificial data in which the relation of the tasks can be set; census data with 199,523
  people for training and 99,762 for validation and test; hundreds of billions of clicks and likes
  from a recommender at Google. PLE: 0.995 billion records of eight days from the videos in Tencent
  News, and Ali-CCP with 84 million records.
- **Census data**, area under the ROC curve for income and marriage, mean of 400 runs: MMoE 0.9359
  and 0.9927, shared network 0.9295 and 0.9921, one model per task 0.9337 and 0.9922. For education
  instead of income: 0.8826, 0.8813 and 0.8792.
- **At Google**, prediction of engagement such as clicks, after 6 million steps: 0.6908, shared
  network 0.6900. With users, engagement rose by 0.25% and satisfaction by 2.65% over the shared
  network.
- **PLE at Tencent**, with users for four weeks, against one model per task: 4.17% more views and
  3.57% more watch time; MMoE 1.94% and 1.73%.
- **PLE on public data:** census 0.9522 and 0.9945, MMoE 0.9393 and 0.9928 in the same test.
  Ali-CCP, clicks and purchases: 0.6112 and 0.6097, MMoE 0.6094 and 0.5738.
- **Our run** of the census example, four rounds through the training data: 0.946 for income and
  0.994 for marriage. The example keeps education as an input, which the paper removes, so the
  values cannot be compared directly.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| Shared network | 1990s | all tasks share the lower layers | — |
| One gate for all tasks (OMoE) | 2018 | a mixture of experts without a choice per task | — |
| Customized Gate Control (CGC) | 2020 | experts per task next to the shared ones, one level | — |
| PLE | 2020 | the same with several levels | — |
| AdaTT | 2023 | tasks also read the experts of other tasks directly | — |
| HoME | 2024 | groups of related tasks with experts of their own, normalized experts | — |
| Sparsely-gated mixture of experts | 2017 | thousands of experts, of which few run | [Sparse MoE](sparse-mixture-of-experts.md) |

## Lineage

- **Predecessors:** learning several tasks with shared layers, the
  [mixture of experts](sparse-mixture-of-experts.md) (1991 and 2017).
- **Successors:** PLE (2020), AdaTT (2023), HoME (2024).

## Strengths and weaknesses

### Strengths

- Learns from the data what the tasks share.
- Hardly larger than a network with shared layers.
- Further tasks are easy to add.
- The gates show which experts a task uses.

### Weaknesses

- All experts are shared, so tasks that contradict each other can still disturb each other; PLE
  addresses this.
- In use, gates can collapse: almost all weight goes to a single expert, as Kuaishou reports.
- All experts run for each example.
- Several losses have to be balanced against each other.

## SiNND

```sinnd
import std.nn

layer HiddenLayers(x: [N, I]; widths: (int...)) -> (y: [N, _]) {
    """ReLU layers: an expert, or the tower of a task."""
    y = x
    for width in widths {
        y = ReLU(Linear(y; out=width))
    }
}

layer Gate(x: [N, I], experts: [N, E, D]; hidden: int = 0, use_bias: bool = false) -> (y: [N, D]) {
    """The mean of the experts, weighted by a softmax over a linear map of the input or of a hidden layer."""
    h = x
    if hidden > 0 {
        h = ReLU(Linear(h; out=hidden))
    }
    share = Softmax(Linear(h; out=E, use_bias), axis=1)
    y = Sum(experts .* Unsqueeze(share, axis=2), axes=1)
}

# --- Multi-gate Mixture-of-Experts (2018) ---

layer MultiGate(x: [N, I]; tasks: int, experts: int, widths: (int...), use_bias: bool) -> (y: [N, tasks, _]) {
    """Shared experts and one gate per task (Eq. 6 to 8)."""
    all = for e in 0:experts {
        yield HiddenLayers(x; widths)
    }
    mixed = for t in 0:tasks {
        yield Gate(x, Stack(all..., axis=1); use_bias)
    }
    y = Stack(mixed..., axis=1)
}

model MMoE(x: [N, features];
           features: int = 499, tasks: int = 2, experts: int = 8, widths: (int...) = (4,), tower: int = 8)
    -> (probability: [N, tasks]) {
    """
    A public example with the census data of the paper: do people earn more than 50,000 dollars, and have they never
    married?
    """
    mixed = MultiGate(x; tasks, experts, widths, use_bias=true)
    answers = for t in 0:tasks {
        yield Softmax(Linear(HiddenLayers(mixed[:, t]; widths=(tower,)), out=2), axis=1)[:, 1]
    }
    probability = Stack(answers..., axis=1)
}

model MMoESynthetic(x: [N, features];
                    features: int = 100, tasks: int = 2, experts: int = 8, widths: (int...) = (16,), tower: int = 8)
    -> (y: [N, tasks]) {
    """The network of the paper for artificial data (section 5.1): two numbers whose relation can be set."""
    mixed = MultiGate(x; tasks, experts, widths, use_bias=false)
    answers = for t in 0:tasks {
        yield Linear(HiddenLayers(mixed[:, t]; widths=(tower,)), out=1)
    }
    y = Concat(answers..., axis=1)
}

# --- Progressive Layered Extraction (2020) ---

layer Extraction(streams: [N, S, I]; own: int, shared: int, widths: (int...), gate: int, last: bool = false)
    -> (y: [N, _, _]) {
    """
    One level. Every task has experts of its own, and the last stream has the shared ones. A task sees its own and
    the shared experts, the shared stream sees all; the last level needs no shared stream.
    """
    private = for t in 0:(S - 1) {
        members = for e in 0:own {
            yield HiddenLayers(streams[:, t]; widths)
        }
        yield Stack(members..., axis=1)
    }
    members = for e in 0:shared {
        yield HiddenLayers(streams[:, S - 1]; widths)
    }
    common = Stack(members..., axis=1)
    mixed = for t in 0:(S - 1) {
        yield Gate(streams[:, t], Concat(private[t], common, axis=1); hidden=gate)
    }
    if last {
        y = Stack(mixed..., axis=1)
    } else {
        y = Stack(mixed..., Gate(streams[:, S - 1], Concat(private..., common, axis=1); hidden=gate), axis=1)
    }
}

model PLE(x: [N, features];
          features: int = 499, tasks: int = 2, levels: int = 2, own: int = 1, shared: int = 1,
          widths: (int...) = (256,), gate: int = 0, tower: (int...) = (256, 128, 64)) -> (probability: [N, tasks]) {
    """
    Progressive Layered Extraction (Figure 5) with two levels, experts of one layer and a tower of three layers per
    task, as in Tencent's experiments.
    """
    streams = Expand(Unsqueeze(x, axis=1), [N, tasks + 1, features])
    for l in 0:(levels - 1) {
        streams = Extraction(streams; own, shared, widths, gate)
    }
    mixed = Extraction(streams; own, shared, widths, gate, last=true)
    answers = for t in 0:tasks {
        yield sigmoid(Linear(HiddenLayers(mixed[:, t]; widths=tower), out=1))
    }
    probability = Concat(answers..., axis=1)
}
```

- **Fidelity:** faithful. `MMoESynthetic` is the network of section 5.1 of the paper; its experts
  and towers have the 13,056 weights stated there. `PLE` follows Figure 5 and Tencent's experiments.
  The authors of both have released no code; with random weights the export agrees with references
  written after the equations within 1e-6.
- **Census example:** `MMoE` follows `keras-mmoe`. We trained our transcription of it on the census
  data; the export gives the same probabilities for all 99,762 test people within 2e-6. The gates
  there have a bias, which the paper does not have. Its experts have one bias each, those of the
  block one per unit, so that it has 24,116 parameters instead of 24,092. The example feeds the raw
  numbers; for our training they were divided by their maximum.
- **Own choices:** the PLE paper does not state the width of the experts and tunes their number; the
  block has 256 units and one expert per kind, and 499 inputs as in the census example. The outputs
  are probabilities; for a number such as the share of a video that was watched, the sigmoid has to
  go.
- **DeepCTR** has other sizes and a hidden layer in the gates of PLE:
  `widths=(256, 128), gate=64, tower=(64,)`. This agrees with a transcription of its code too. Its
  shared gate in the last level has no effect and is left out.
- **Parameters:** `MMoESynthetic` has 14,818 and `PLE` 799,911.
- **Std ops:** `ReLU`, `Linear`, `Softmax`, `Sum`, `Unsqueeze`, `Stack`, `Concat`, `Expand`,
  `sigmoid`.
- **Local layers:** `HiddenLayers` (an expert or a tower), `Gate`, `MultiGate` and `Extraction` (one
  level of PLE).
- **ONNX:** all models export with `sinnd-onnx`: `MMoE` has 83 nodes, `MMoESynthetic` 73 and `PLE`
  128.

## References

- **Paper:** Jiaqi Ma, Zhe Zhao, Xinyang Yi, Jilin Chen, Lichan Hong, Ed H. Chi, "Modeling Task
  Relationships in Multi-task Learning with Multi-gate Mixture-of-Experts", KDD 2018,
  <https://doi.org/10.1145/3219819.3220007>,
  <https://research.google/pubs/modeling-task-relationships-in-multi-task-learning-with-multi-gate-mixture-of-experts/>
- **Paper (PLE):** Hongyan Tang, Junning Liu, Ming Zhao, Xudong Gong, "Progressive Layered
  Extraction (PLE): A Novel Multi-Task Learning (MTL) Model for Personalized Recommendations",
  RecSys 2020, <https://doi.org/10.1145/3383313.3412236>
- **Reference implementation:** census example, <https://github.com/drawbridge/keras-mmoe>;
  DeepCTR-Torch,
  <https://github.com/shenweichen/DeepCTR-Torch/tree/master/deepctr_torch/models/multitask>
- **Further reading:** Danwei Li et al., "AdaTT: Adaptive Task-to-Task Fusion Network for Multitask
  Learning in Recommendations", KDD 2023, <https://arxiv.org/abs/2304.04959>; Xu Wang et al., "HoME:
  Hierarchy of Multi-Gate Experts for Multi-Task Learning at Kuaishou", 2024,
  <https://arxiv.org/abs/2408.05430>
