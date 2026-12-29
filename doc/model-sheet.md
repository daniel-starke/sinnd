# Model sheet template

**Status:** Version 1.1.0 (2026-12-29)

A model sheet describes one neural network architecture family in the knowledge base `kb/`. Every
sheet is `kb/<slug>.md` and follows the template at the end of this document. `kb/README.md` is
the index of all sheets, grouped by field and in order of publication. How to find facts, check a
block against a reference and avoid known traps is in [`model-notes.md`](model-notes.md).

## Conventions

### Scope of a sheet

- One sheet per **architecture family** (ResNet, ViT, LLaMA). Sizes and versions of the family
  (ResNet-18/50/152, Llama 2/3) are *common deviations* of that sheet.
- A successor gets its own sheet when it brings a new key idea (ResNeXt next to ResNet, Swin next
  to ViT). Its sheet links back as a predecessor.
- `<slug>` is the lower-case family name in kebab-case (`resnet`, `vision-transformer`,
  `deepseek-v3`). It never changes once a sheet exists, since other sheets link to it.

### Front matter

The YAML front matter is the machine-readable part of the sheet. Keys appear in the order of the
template; optional keys are left out when unknown, never filled with guesses.

| Key | Required | Content |
|---|:--:|---|
| `name` | yes | Common name of the family as written by its authors. |
| `aliases` | no | Other names and abbreviations. |
| `authors` | yes | Authors of the original paper (first five, then `et al.`). |
| `organization` | no | Affiliations of the original authors. |
| `published` | yes | Date of the first public version (arXiv v1, blog post or release), `YYYY-MM-DD`, or `YYYY-MM` if the day is unknown. |
| `venue` | no | Peer-reviewed venue with year, e.g. `CVPR 2016`. |
| `field` | yes | Primary field from the field list below. |
| `fields` | no | Further fields the family is commonly used in. |
| `tags` | yes | Lower-case keywords: building blocks, paradigms (`cnn`, `transformer`, `moe`, `ssm`, `diffusion`, `self-supervised`, ...). |
| `parameters` | yes | Map of common variants to parameter counts, e.g. `ResNet-50: 25.6M`. Units `K`, `M`, `B`, `T`; for mixture-of-experts write `total / active`, e.g. `671B / 37B`. |
| `compute` | no | Map of variants to inference cost as reported, with unit and input, e.g. `ResNet-50: 4.1 GMACs @ 224²`. Always say `MACs` or `FLOPs`. |
| `license` | no | License of the official code and weights. |
| `sinnd` | yes | Fidelity of the SiNND block: `faithful` (one real variant exactly), `simplified` (structure kept, details left out) or `sketch` (only the key block). |

Fields: `fundamental`, `vision/classification`, `vision/detection`, `vision/segmentation`,
`vision/dense` (depth, flow, pose), `vision/3d`, `vision/video`, `vision/restoration`,
`vision/self-supervised`, `generative/image`, `generative/video`, `language`,
`language/embedding`, `sequence` (recurrent and state-space models), `speech`, `audio`,
`multimodal`, `graph`, `reinforcement-learning`, `robotics`, `recommendation`, `tabular`,
`time-series`, `science`.

### Sections

- **Summary** (the paragraph below the title): one or two sentences, what it is and why it matters.
- **Purpose and applications**: the problem it was built for and where it is used today.
- **Key innovations**: only ideas introduced by this family; leave the section out if there are
  none (e.g. a scaled-up re-implementation), and say where the idea came from instead in
  *Lineage*.
- **Architecture**: prose and a data flow from input to output, with typical shapes of a reference
  variant (`[N, 3, 224, 224]`). Use the dimension names of the SiNND block.
- **Features**: properties a user sees: input modalities, resolution or context length,
  conditioning, streaming, pre-trained checkpoints, quantization friendliness.
- **Compute and data**: training data, training cost if reported, and one headline benchmark result
  per main variant with its metric (ImageNet top-1, MMLU, WER, ...).
- **Common deviations**: a table of variants and close relatives with year and change. The
  *Sheet* column links to the kb sheet (`[ResNeXt](resnext.md)`) when the variant has one planned
  or written, else it holds `—`.
- **Lineage**: predecessors and successors, as kb links where possible.
- **Strengths and weaknesses**: two bullet lists, short and concrete; compare with named
  alternatives.
- **SiNND**: the focused block and notes, see below.
- **References**: original paper (arXiv or DOI, required), official code (if any) and a reference
  implementation or model card (torchvision, timm, Hugging Face, ...). Further papers of the
  deviations are optional.

### Facts

- Every number, date, name and comparison is confirmed by a fetched source or computed from the
  graph, never written from memory. What no source confirms is left out.
- `compute` holds the cost of inference only; training costs belong to *Compute and data*.
- References are opened and carry the title and authors as published, the original paper first.
- The notes describe checks that were made and can be repeated. They name no local paths, scripts or
  working sessions.

### SiNND block

- The block shows the complete model: the whole path at test time with encoders, heads, decoding,
  sampling and suppression of duplicates, as far as SiNND can express it. `simplified` and `sketch`
  need a reason in the notes. The block elaborates and can be drawn with `sinnd-viz`. A second
  network that belongs to the architecture (such as a GAN's discriminator) may follow as a further
  `model`; every model of the block must elaborate.
- It is a complete file (info string ```` ```sinnd ````): it must pass `sinnd-check` without
  errors or warnings, be formatted canonically (`sinnd-check --format`) and is checked by the kb
  conformance test like the code blocks of the spec.
- It uses `std` ops wherever they fit. An op that the block needs and that is missing in `std` goes
  into `std/` (full procedure of *Adding a standard library op* in `AGENTS.md`) if it is reusable
  by several sheets or has an ONNX op; otherwise it is written as a `layer` inside the block.
- Axis moves are written with `Rearrange` and named axes (`Rearrange(x, [N, C, H, W],
  [N, (H, W), C])`), not as `Reshape`/`Permute` chains; `x'` swaps the last two axes. A
  hyper-parameter passed under its own name is punned (`f(x; heads)`), and convolutions that
  keep the size use `pad=:same`.
- The model is named after the family in PascalCase (`ResNet`, `VisionTransformer`); names of
  models are unique across the kb. Hyper-parameter defaults are those of the released or published
  reference variant, also for large models.
- Docstrings name the paper's terms. The length follows from the model; there is no limit.
- The exported parameter count equals the released checkpoint (without buffers and tied copies) or
  the paper, and the notes explain any difference.
- The export is compared with a reference: released weights if they fit, else random weights at a
  reduced size. The reference is a library or a transcription of the official code, never of the
  block.
- The notes state the fidelity (front matter `sinnd`), what is left out, the `std` ops used, ops
  that had to be written as layers and whether `sinnd-onnx` exports the model, with the number of
  its nodes.

## Template

Copy everything inside the fence to `kb/<slug>.md`, replace the placeholders `<...>` and delete
the comment lines.

````markdown
---
name: <Name>
aliases: [<Alias>, <Abbreviation>]
authors: [<First Author>, <Second Author>, et al.]
organization: [<Organization>]
published: <YYYY-MM-DD>
venue: <Venue YYYY>
field: <field>
fields: [<field>, <field>]
tags: [<tag>, <tag>]
parameters:
  <Variant>: <N>M
  <Variant>: <N>B / <N>B
compute:
  <Variant>: <N> GMACs @ <input>
license: <License>
sinnd: faithful | simplified | sketch
---

# <Name>

<One or two sentences: what it is and why it matters.>

## Purpose and applications

<The problem it was built for; main applications today.>

## Key innovations

<!-- Leave the section out if the family introduced no new idea. -->
- **<Idea>**: <what it is and what it solves>.

## Architecture

<Prose overview of the structure, reference variant: <Variant>.>

| Stage | Operation | Output shape |
|---|---|---|
| Input | <...> | `[N, C, H, W]` |
| <Stage> | <...> | `[...]` |
| Output | <...> | `[N, classes]` |

## Features

- <Input modality, resolution or context length, conditioning, streaming, checkpoints, ...>

## Compute and data

- **Training data:** <dataset(s), size>.
- **Training cost:** <hardware, time or tokens, if reported>.
- **Results:** <Variant>: <metric> <value> on <benchmark>.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| <Variant> | <YYYY> | <what differs> | [<Name>](<slug>.md) |
| <Variant> | <YYYY> | <what differs> | — |

## Lineage

- **Predecessors:** [<Name>](<slug>.md), <Name>.
- **Successors:** [<Name>](<slug>.md).

## Strengths and weaknesses

### Strengths

- <Strength>.

### Weaknesses

- <Weakness>.

## SiNND

```sinnd
import std.nn

layer <Block>(x: [N, C, H, W]; <hyper-parameters>) -> (y: [N, C, H, W]) {
    """<Key block in the paper's terms.>"""
    ...
}

model <Name>(x: [N, 3, 224, 224]; <hyper-parameters>) -> (y: [N, classes]) {
    """<Reference or reduced variant.>"""
    ...
}
```

- **Fidelity:** <faithful | simplified | sketch>: <what is left out, which variant>.
- **Std ops:** <ops of std used>.
- **Local layers:** <ops written as layers in the block, or none>.
- **ONNX:** <exports with `sinnd-onnx` | does not export because ...>.

## References

- **Paper:** <Authors>, "<Title>", <venue or arXiv>, <YYYY>. <https://arxiv.org/abs/...>
- **Code:** <https://github.com/...>
- **Reference implementation:** <https://...>
- **Further reading:** <optional papers of the deviations>
````
