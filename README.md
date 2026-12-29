# <img src="doc/icon.svg" alt="" width="48" height="48" align="top"> SiNND

SiNND (Simple Neural Network Definition) is a human-oriented language for describing neural
network models. It borrows the graph semantics of ONNX and the textual approach of NNEF, but
optimizes for the reader instead of a runtime.

This repository holds the language specification, its Rust toolchain and a knowledge base of model
sheets.

## Documents

| Document                                               | Content                              |
|--------------------------------------------------------|--------------------------------------|
| [`doc/sinnd-spec.md`](doc/sinnd-spec.md)               | Language specification.              |
| [`doc/sinnd-interop.md`](doc/sinnd-interop.md)         | Mapping to and from ONNX (and NNEF). |
| [`doc/sinnd-diagnostics.md`](doc/sinnd-diagnostics.md) | Diagnostic codes of the toolchain.   |

## Knowledge base

[`kb/`](kb/README.md) holds model sheets of common neural network architecture families, from the
multilayer perceptron to current language models. Each sheet explains the architecture with its
variants, strengths and references, and describes it as a complete SiNND model that passes
`sinnd-check`. The conventions are in [`doc/model-sheet.md`](doc/model-sheet.md).

## Apps

| App           | Purpose                                                          |
|---------------|------------------------------------------------------------------|
| `sinnd-check` | Validates and elaborates `.sinnd` files and reports diagnostics. |
| `sinnd-viz`   | Renders models as SVG, or as PNG (feature `png`, on by default). |
| `sinnd-onnx`  | Exports SiNND models to ONNX and imports ONNX models as SiNND.   |

All apps print
diagnostics to stderr as `<file>:<line>:<col>: error[E0001]: <message>` with the source line, and
exit with `0` on success, `1` on errors in the input, `2` on an invalid command line and `3` on an
I/O failure. A file name `-` is stdin or stdout.

### `sinnd-check`

```sh
sinnd-check [options] <file>...
```

Loads each file with its imports, checks it and elaborates its models: the one `-m <name>` selects,
else every model of the file. A file without models is a library and is only checked.

| Option                          | Meaning                                                                                                                                              |
|---------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------|
| `-m`, `--model <name>`          | Elaborate only the model `<name>` of each file.                                                                                                      |
| `-D <name>=<value>`             | Set a hyper-parameter of the model; the value is a static expression (`-D depth=12`, `-D shape=[3,224,224]`).                                        |
| `-W error`                      | Turn warnings into errors (they keep their `W` code).                                                                                                |
| `--dump ast\|definition\|graph` | Print the AST (S-expressions), the definition views of the layers and models (bindings with shapes and callees) or the elaborated graph; repeatable. |
| `--detail brief\|normal\|full`  | Detail of `--dump definition`: bindings only, plus callees (default), plus ops.                                                                      |
| `--format`                      | Print the formatted file after checking that it parses to the same AST.                                                                              |
| `-o`, `--output <file>`         | Write the dumps or the formatted text to `<file>` instead of stdout.                                                                                 |
| `--rewrite <file>`              | Check the `@rewrite` rules of `<file>` and show their matches in `--dump graph` as collapsed layer calls (spec §15.3); repeatable.                   |

With several files, the output of each file starts with a line `==> <file> <==`.

### `sinnd-viz`

```sh
sinnd-viz [options] <file>
```

Draws a chart of one definition of the file: by default the elaborated model (the one `-m`
selects, else the only model of the file) with concrete hyper-parameters and only the active
branches; with `--layer <name>` the definition view of a layer or model, with symbolic
hyper-parameters and all static branches. The output is SVG, or PNG if the output file ends in
`.png` (or with `--to png`). Without `-o`, the SVG goes to stdout. The text of a PNG is drawn with
the embedded font, never with system fonts.

| Option                          | Meaning                                                                                                                                     |
|---------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------|
| `-o`, `--output <file>`         | Write the chart to `<file>`; the extension `.svg` or `.png` gives the format.                                                               |
| `--to svg\|png`                 | Output format, instead of the extension of `-o`. PNG needs `-o` (`-o -` for stdout).                                                        |
| `--view elaborated\|definition` | Elaborated model (default) or definition view; `--view definition` without `--layer` draws the model's definition.                          |
| `--layer <name>`                | Draw the definition view of the layer or model `<name>` of the file (implies `--view definition`).                                          |
| `--expand <depth>`              | Expand layer calls nested less deeply than `<depth>` (default 1: the layers the model calls). `@collapsed` and `@expanded` take precedence. |
| `-m`, `--model <name>`          | Draw the model `<name>`; needed if the file has several.                                                                                    |
| `-D <name>=<value>`             | Set a hyper-parameter of the model, as with `sinnd-check`.                                                                                  |
| `--direction down\|right`       | Flow from top to bottom (default) or from left to right.                                                                                    |
| `--theme light\|dark`           | Colors (default `light`).                                                                                                                   |
| `--embed-font`                  | Embed the font subset in the SVG (about 150 KB), so browsers without DejaVu Sans draw the text as measured.                                 |
| `--scale <factor>`              | Pixels per SVG unit of a PNG (default 1).                                                                                                   |
| `--rewrite <file>`              | Draw matches of the `@rewrite` layers of `<file>` in the elaborated view as collapsed layer calls (spec §15.3); repeatable.                 |
| `-W error`                      | Turn warnings into errors.                                                                                                                  |

Options that have no effect on the chosen output or view (`--scale` with SVG, `--embed-font` with
PNG, `--expand`, `-D` or `--rewrite` with the definition view) are reported as warnings and
ignored; with `-W error` they are command-line errors.

```sh
sinnd-viz resnet.sinnd -D classes=1000 -o resnet.svg
sinnd-viz resnet.sinnd --layer BasicBlock --direction right -o block.png --scale 2
```

### `sinnd-onnx`

```sh
sinnd-onnx [options] <model.sinnd> -o <model.onnx>
sinnd-onnx [options] <model.onnx> [-o <model.sinnd>]
```

The direction comes from the extension of the input.

Exports a model (the one `-m` selects, else the only model of the file) to ONNX, by default opset
23 with IR version 11 (`doc/sinnd-interop.md`). Layers are inlined, `cond`, `scan` and `while`
become `If`, `Scan` and `Loop`, and ops map through their `@onnx` annotations; std ops without a
direct ONNX operator (`Linear`, `SiLU`, the recurrent cells, ...) or whose operator needs a newer
opset are exported through their decomposition layers. Model inputs and outputs keep their SiNND
names, parameters are named by member path (`blocks[3].attn.weight`), all other nodes and values
by stable id. Symbolic dims stay symbolic (`dim_param`) and are computed at run time where values
need them. The model is binary, so `-o` is needed (`-o -` for stdout).

| Option                                    | Meaning                                                                                                                                                                                                                                                                              |
|-------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `-o`, `--output <file>`                   | Write the ONNX model to `<file>`.                                                                                                                                                                                                                                                    |
| `-m`, `--model <name>`                    | Export the model `<name>`; needed if the file has several.                                                                                                                                                                                                                           |
| `-D <name>=<value>`                       | Set a hyper-parameter of the model, as with `sinnd-check`.                                                                                                                                                                                                                           |
| `--opset <n>`                             | Opset of the default domain, 18 to 23 (default 23); ops the opset lacks are decomposed.                                                                                                                                                                                              |
| `--weights inputs\|zeros\|random\|<file>` | Parameters as graph inputs (default), or as initializers with zeros, random data (`@init` hints, deterministic) or the tensors of a checkpoint `<file>.safetensors` or `<file>.onnx` (its initializers), looked up by member path or `@onnx_name`. `state` is always an initializer. |
| `--seed <n>`                              | Seed of `--weights random` (default 0).                                                                                                                                                                                                                                              |
| `--dtype <input>=<type>`                  | Element type of a model input (`tokens=int64`); wins over `@dtype`. Inputs default to `float`.                                                                                                                                                                                       |
| `--real-type <type>`                      | Element type of parameters, state and float constants: `float` (default), `float16`, `bfloat16`, `double`.                                                                                                                                                                           |
| `--functions`                             | Export each distinct layer instantiation as a model-local function (domain `sinnd.local`).                                                                                                                                                                                           |
| `--no-custom-ops`                         | Report ops without ONNX mapping as errors instead of exporting them as custom ops (`sinnd.custom`).                                                                                                                                                                                  |
| `--drop-dropout`                          | Leave `Dropout` out of the model.                                                                                                                                                                                                                                                    |
| `--dim-names unnamed\|generated`          | Dims of symbolic expressions without name (default) or with a generated `dim_param` (`H_div_2`).                                                                                                                                                                                     |
| `--external-data <file>`                  | Write the data of initializers of at least 1 KiB to `<file>`, a relative path from the directory of `-o` (ONNX external data), so models beyond protobuf's 2 GiB export. External data of ONNX inputs and checkpoints is read from next to them.                                     |
| `-W error`                                | Turn warnings (inserted casts, custom ops) into errors.                                                                                                                                                                                                                              |

```sh
sinnd-onnx gpt.sinnd --dtype tokens=int64 -o gpt.onnx
sinnd-onnx resnet.sinnd --opset 18 --weights random --seed 1 -o resnet.onnx
```

An `.onnx` input is imported (`doc/sinnd-interop.md` §5) and written as SiNND text to `-o`, else
to stdout, after it passed the checks and elaborated. The graph becomes a model; nodes become
calls of the std ops whose `@onnx` annotations give them back, indexing, constants or (with a
warning) calls of `op`s declared from the nodes; functions become layers and `If`, `Scan` and
`Loop` become `cond`, `scan` and `while`. Shape computations fold into symbolic dims, so
`Reshape(x, Concat(Gather(Shape(x), 0), [64]))` is `Reshape(x, [N, 64])`. Initializers and inputs
that feed the weights of an op call become its params; other float initializers are params of the
model. ONNX names that SiNND names cannot reproduce are kept in `@onnx_name`, so exporting the
import gives the original names back; exporting the import of an export gives a model that is
structurally equal to the first export. Known limits: graph output names that are no identifiers
are sanitized, and layers imported from functions take their weights as inputs.

| Option                  | Meaning                                                                                                                             |
|-------------------------|-------------------------------------------------------------------------------------------------------------------------------------|
| `-o`, `--output <file>` | Write the SiNND text to `<file>` instead of stdout.                                                                                 |
| `--raise`               | Replace subgraphs that equal the decompositions of std ops (`MatMul` + `Add` → `Linear`, ...) by the ops, marked `@note("raised")`. |
| `-W error`              | Turn warnings (generated ops, dropped metadata) into errors.                                                                        |

```sh
sinnd-onnx resnet.onnx --raise -o resnet.sinnd
```

With a checkpoint, the dims of each tensor must match; float tensors of another float type are
converted to `--real-type` (with a warning), a missing `param` is an error and a missing `state`
gets zeros (with a warning). Since an import keeps the ONNX names, an imported model can be edited
and exported with its original weights:

```sh
sinnd-onnx resnet.onnx -o resnet.sinnd
sinnd-onnx resnet.sinnd --weights resnet.onnx -o resnet-edited.onnx
```

## Libraries

| Crate          | Purpose                                                                                                                              |
|----------------|--------------------------------------------------------------------------------------------------------------------------------------|
| `sinnd`        | Language library: parser, formatter, modules, static semantics, shapes, elaboration, graph IR, graph rewriting, syntax highlighting. |
| `sinnd-render` | Chart model, layered layout and SVG writer.                                                                                          |
| `sinnd-cli`    | Support shared by the apps.                                                                                                          |

## Build

Needs a stable Rust toolchain (1.88 or later) and nothing else; it builds on every platform the
Rust standard library supports.

```sh
cargo build --release
cargo test --workspace
```

`cargo build -p sinnd-viz --no-default-features` builds an SVG-only visualizer without the PNG
dependencies.

## License

MIT, see [`LICENSE`](LICENSE) and [`THIRD-PARTY-NOTICES.md`](THIRD-PARTY-NOTICES.md).

## AI Assistance Disclaimer

This software was developed with the assistance of AI-based tools.
All design decisions and final content remain the responsibility of the human author.

Users should be aware that AI-assisted code generation may introduce subtle errors,
security vulnerabilities, or suboptimal patterns that standard review processes
might not catch. Independent review and thorough testing before use in production
environments is strongly recommended.
