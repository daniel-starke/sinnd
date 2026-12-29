# kb helper scripts

Helpers for writing model sheets (`kb/`) with fewer tool calls and smaller outputs.
Run them with `python -I scripts/<name>.py` from the repository root; they need the release
binaries (`cargo build --release`). Downloads and working files go to `kb-cache/<slug>/`,
which git ignores and which survives sessions, so nothing is fetched twice. The rules of a sheet are
in `doc/model-sheet.md`, findings about sources, references and onnxruntime in `doc/model-notes.md`.

| Script | Replaces |
|---|---|
| `kb_fetch.py <slug> <arxiv-id> gh:owner/repo@ref/path hf:org/model ...` | curl + pdftotext + arXiv abstract scraping, one call per file |
| `kb_src.py <file.py> --outline` / `<file.py> Class Class.method` | `sed -n a,bp` slices through official code |
| `kb_std.py [regex]` | reading `std/*.sinnd` and spec Appendix B for op names and hyper-parameters |
| `kb_block.py <slug> [--export] [--fix-format] [--splice] [--graph]` | separate sinnd-check, `--format` + diff, export and parameter-count calls; rewriting the sheet to change the block |
| `kb_lint.py <slug>...` / `--all` [--no-export] [--offline] | checking references, links, index, notes, idioms and parameter counts of a sheet by hand |
| `kb_verify.py` (module) | per-model boilerplate of verification scripts: random or released weights into the export, run, compare |

## Per-sheet flow

1. `kb_fetch.py <slug> <paper ids> gh:<official repo>@<tag>` and, if released on Hugging Face,
   `hf:<org>/<model>` (config, tensor names and shapes, exact total without downloading weights).
   `.meta` holds title, authors and v1 date for the front matter.
2. `kb_src.py <file> --outline`, then print only the classes and functions the block needs.
   Grep the paper text (`<id>.txt`) for the numbers of the sheet; never read it whole.
3. Write the block in `kb-cache/<slug>/<slug>.sinnd`; `kb_std.py <regex>` for signatures.
   `kb_block.py <slug> --fix-format --export` until it is clean and the parameter count matches.
4. Write the sheet prose with the block placeholder, then `kb_block.py <slug> --splice`.
5. Verify numerically (below), then `kb_block.py <slug> --graph`.
6. Add the sheet to `kb/README.md` and run `kb_lint.py <slug>`. Its findings are hints: fix each one or
   accept it knowingly, such as a release that is older than the arXiv version.

## Verification with `kb_verify.py`

```python
import sys; sys.path.insert(0, "scripts")
import kb_verify as kv
onnx_path = "kb-cache/vit/vit.onnx"                  # from kb_block.py --export
sd = kv.load_checkpoint("kb-cache/vit/model.safetensors")
order = kv.natural_order(sd, priority=("^vit$", "^embeddings$", "^encoder$", "^query$", "^key$",
                                       "^value$", "^output$", "^classifier$"))
mapping = kv.auto_map(onnx_path, sd, names=order)            # transposes MatMul weights itself
kv.print_mapping(mapping, only_suspicious=True)              # skipped/missing rows only
out = kv.run(kv.fill(onnx_path, [m.value for m in mapping], "released"), img=kv.image(...))
```

If a reference implementation can run locally (torchvision), compare against it directly: load
the same state dict into both, as tested with ResNet-50 (`auto_map` maps all 267 tensors).
Without released weights use `kv.random_fill(onnx_path, seed)` (fan-in scaled, BN near identity,
output std ~0.3 on ResNet-50) and `kv.Stream(values).take(shape)` in the own transcription.

## SiNND pitfalls that cost iterations before

- `arange(T)` is an integer tensor and ONNX divides integers without remainder: positions that are
  scaled are `arange(T, step=1.0)`.
- A `for` whose body yields a tuple binds a tuple: `(a, b) = for ...` (E0052); `yield` only at
  the top level of the loop body (E0067).
- `fill` / `Reshape` accept at most one `_` dim (E0092).
- A loop variable cannot reuse a bound name, e.g. `for x in ...` when `x` is an input (E0037).
- A hyper-parameter named `size` shadows the builtin `size(x, axis)` (E0061).
- `&&`, `||`, `==`, `<`, `÷`, `%`, `^` are static only; tensors use the dotted forms or ops
  (E0048). Integer tensors divide with `FloorDiv` and `Mod`.
- `let` binds static values and shared instances; a tensor-valued `if` condition is E0050.
- A symbolic dim needed at run time must be a dim of some input (E0107).
- Shared (`let`) instances bind only the shape symbols their params depend on (spec §9.2), so
  heads can be shared across pyramid levels.
