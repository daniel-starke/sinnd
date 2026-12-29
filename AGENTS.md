# AGENTS.md

Guidance for AI agents and contributors working on this repository.

## Project

SiNND (Simple Neural Network Definition) is a human-oriented language for describing neural
network models, and this repository is its Rust toolchain: a language library, a renderer library
and three command-line apps (validator, visualizer, ONNX converter). It targets every platform the
Rust standard library supports (Linux, macOS, Windows, ...). MIT licensed, author Daniel Starke.

The language is specified in `doc/sinnd-spec.md` (referred to as "the spec", sections as §n), the
ONNX mapping in `doc/sinnd-interop.md` ("interop §n"). These documents are the source of truth;
the code follows them. NNEF, which the interop document also describes, is out of scope.

## Layout

| Path | Purpose |
|---|---|
| `doc/sinnd-spec.md` | Language specification. |
| `doc/sinnd-interop.md` | ONNX (and NNEF) mapping. Only the ONNX parts are implemented. |
| `doc/sinnd-diagnostics.md` | Table of all diagnostic codes with message, cause and spec section. |
| `doc/model-sheet.md` | Template and conventions of the model sheets in `kb/`. |
| `doc/model-notes.md` | How to find facts for model sheets, check blocks against references, and known traps. |
| `kb/` | Knowledge base: one model sheet per architecture family (`<slug>.md`), index `README.md`. |
| `crates/sinnd` | Language library: lexer, parser, AST, formatter, modules, static semantics, shapes, elaboration, graph IR, graph rewriting, diagnostics, syntax highlighting. |
| `crates/sinnd/src/text/` | Generic byte scanner `parser.rs`, `charset.rs` and `tst.rs` (`SymbolMap`, ternary search tree). |
| `crates/sinnd/std/` | Standard library written in SiNND (`core.sinnd`, `nn.sinnd`, `decomp/*.sinnd`), embedded with `include_str!`. |
| `crates/sinnd-cli` | Support shared by the apps: `getopt.rs`, diagnostic printing, input/output files, exit codes. |
| `crates/sinnd-render` | Renderer library: chart model from the graph IR, layered layout, SVG writer. The embedded font is its default feature `embedded-font`. |
| `crates/sinnd-render/src/font_metrics.rs` | **Generated** glyph advances and kerning of the embedded font (`cargo xtask update-font`). |
| `crates/sinnd-render/assets/` | **Generated** subset of the embedded font (`cargo xtask update-font`). |
| `crates/sinnd-check` | Validator app `sinnd-check`: parses, resolves and elaborates, reports diagnostics. |
| `crates/sinnd-viz` | Visualizer app `sinnd-viz`: SVG output, PNG through `resvg` (feature `png`). |
| `crates/sinnd-onnx` | Converter app `sinnd-onnx`: own protobuf codec, SiNND → ONNX export and ONNX → SiNND import. |
| `crates/sinnd-testing` | Dev-dependency only: deterministic `Lcg` and `for_each_case`, which runs random test cases on all cores, and `map_on_all_cores` for a list of test inputs. |
| `crates/xtask` | Development tasks run with `cargo xtask`. |

Every app crate is a thin `main.rs` (argument parsing, I/O, exit code) over a `lib.rs` of the same
crate that holds the logic, so integration tests can call it without spawning processes.

### Pipeline

```
.sinnd text ─ lexer ─ parser ─► AST ─ modules ─ resolver ─ checks ─► elaborator ─► graph IR
                                 ▲                                                    │
                     formatter ◄─┘                         sinnd-check, sinnd-render, ONNX export
ONNX ─ protobuf reader ─ import ─► AST ─ formatter ─► .sinnd text
```

- **AST** (`sinnd::ast`): the file as written, every node with a `Span`, including redundant
  parentheses. `ast::dump` prints it as S-expressions without spans (`--dump ast`, golden tests).
  The formatter prints it back, keeping Unicode or ASCII operator spellings as written (spec
  §8.4). Given the source, it also keeps comments, literal spellings, the author's line breaks
  inside statements and up to one blank line; spacing and 4-space indentation are canonical.
  Without source (generated ASTs) it adds the parentheses precedence needs.
- **Definition view**: the resolved but not elaborated AST of one definition (symbolic
  hyper-parameters, all static branches). Charts of a single `layer` use it.
- **Graph IR** (`sinnd::graph`): the elaborated hierarchical graph of spec §15.1 with stable node
  ids, shapes, member paths (interop §3.6), shared-instance identities, frames for `for`, `scan`,
  `while`, `cond` and clusters for `group` and multi-node annotations. Renderer and exporter only
  read the graph IR; they never re-run semantics.
- The ONNX importer produces an AST, prints it with the formatter and must validate the result
  through the normal pipeline (interop §5.4).
- **Rewriting** (`sinnd::rewrite`, spec §15.3) replaces matches of `@rewrite` layers in the graph
  IR by layer nodes that wrap the matched nodes, for `sinnd-viz` and `sinnd-check --dump graph`
  only; exporters never see a rewritten graph. Rule files are loaded into the program of the
  model with `modules::load_program_with`. Like raising (`sinnd-onnx/src/import/raise.rs`), it
  matches a layer body backwards, solves the hyper-parameters with `sinnd::solve`, elaborates the
  layer and compares node by node.

`sinnd-render` has two front ends (definition view, graph IR) over one chart model: nodes, ports,
edges, nested clusters and frames with labels. The layout is an own layered (Sugiyama) layout for
compound graphs: every expanded container is laid out on its own (innermost first) and becomes a
box in its parent, edges are split at container borders into ports shared per value; each level
gets cycle removal (loop back-edges), layering, crossing reduction, coordinate assignment and
orthogonal edge routing (tracks between layers, back-edges in channels right of the content).
The flow runs top to bottom or left to right (the layout frame is transposed). Text is measured
through the `text::TextMeasure` trait: `font::EmbeddedFont` uses the generated font metrics (feature
`embedded-font`, default), so the layout needs no font engine; a host (such as an editor plugin)
may pass its own text engine and build without the feature. The layout keeps every measured line
in the `Layout`, so the SVG writer never measures; it writes `<text>`, or glyph outlines of a host
`text::TextOutline` (`write_svg_with`). The SVG uses presentation attributes, no style sheet (only
the optional embedded `@font-face`), grouped in layers (`containers`, `edges`, `labels`, `nodes`)
whose groups carry the shared attributes, so browsers and resvg draw it alike; edges hop over
crossing edges (bridges) and branch with dots, labels sit on chips, nodes have a soft shadow.
Colors (light and dark theme) and all sizes live in `sinnd-render/src/theme.rs`. The layout
reuses its buffers in the hot loops (crossing reduction, coordinate rounds); keep it that way. `sinnd-viz` turns that SVG into a PNG with resvg, which loads the embedded
font from memory (no system fonts), so PNGs are identical on every platform.

## Build and test

```sh
cargo fmt --all
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo clippy -p sinnd-viz --all-targets --no-default-features -- -D warnings
cargo clippy -p sinnd-render --all-targets --no-default-features -- -D warnings
cargo build --release
```

Random input tests run with a small iteration count by default; run them long before finishing a
change to a parser, the elaborator or the protobuf reader:

```sh
RANDOM_ITERATIONS=1000000 cargo test --release --workspace random
```

`RANDOM_ITERATIONS` is the number of cases of each random test. Expensive random tests run their
cases on all cores with `sinnd_testing::for_each_case`: every case has its own generator
(`Lcg::for_case` of the test seed and the case number), so it does not depend on the thread count;
a failing case prints `RANDOM_CASE=<n>`, which reruns only that case, and `RANDOM_THREADS=<n>`
limits the threads. Use it for any random test whose cases take more than a few microseconds.
`cargo test --release` builds with the `bench` profile (no LTO, many codegen units).

Golden files (expected diagnostics, formatter output, SVGs, ONNX dumps) live next to their tests in
`crates/<crate>/tests/`. `SINND_BLESS=1 cargo test` rewrites them; review every blessed diff.
Graph dumps of kb models above 1 MiB (`crates/sinnd/tests/kb/<model>.graph`) are stored as one
line with FNV-1a hash, byte count and line count; to review such a change, compare the
`sinnd-check --dump graph -m <model>` output of the old and the new block.

Development tasks:

```sh
cargo xtask update-font             # subset the embedded font -> assets/, font_metrics.rs
cargo xtask check-codec [<dir>]     # .onnx files through the protobuf codec, compared with onnx
cargo xtask verify-onnx [<dir>]     # exported test models through onnx.checker and onnxruntime
```

`verify-onnx` uses a local Python with `onnx` and `onnxruntime`, `check-codec` one with `onnx`
(`$PYTHON`, else `python3` or `python`; without `<dir>` it reads the backend test models of the
`onnx` package). They are development checks only, never a build or test dependency. Run
`check-codec` after changing the protobuf codec or the ONNX messages. CI runs build, tests and clippy on Linux, macOS and Windows.

Before finishing a change run `cargo fmt --all`, `cargo test --workspace` and all three clippy
commands. Keep all of them warning free.

## Hard rules

- **Spec first:** implement what the spec says. If the spec is ambiguous, contradicts itself or
  makes a feature impossible, stop and ask; never resolve it silently in code. An agreed spec
  change is made in `doc/` in the same change as the code, with the status line (version, date)
  updated. Every code block in the spec and in the interop document that is marked as a complete
  file must pass `sinnd-check` (the conformance test in `crates/sinnd/tests/spec_examples.rs`).
  The info string marks the kind: ```` ```sinnd ```` complete file, ```` ```sinnd syntax ````
  complete file that only has to parse, ```` ```sinnd fragment ```` statements (parsed inside a
  dummy layer), ```` ```sinnd partial ```` elided with `...` (lexed only). Parsed blocks must be
  formatted canonically.
- **Portability:** only `std`, no OS specific APIs, no `#[cfg(target_os)]` and no toolchain
  specific configuration (no MSVC or GNU only flags, linkers or targets). Paths are `std::path`,
  input accepts LF and CRLF, output uses LF.
- **Determinism:** the same input and options give byte-identical output (diagnostics, SVG, PNG,
  ONNX, formatter) on every platform and run. Never let `HashMap`/`HashSet` iteration order reach
  output; use `BTreeMap`, sorted `Vec`s or insertion-ordered maps. Format floats with an own
  deterministic formatter (shortest round-trip, fixed precision for SVG coordinates).
- **Dependencies:** runtime dependencies are minimal. `sinnd`, `sinnd-cli`, `sinnd-render`,
  `sinnd-check` and `sinnd-onnx` use `std` only. `sinnd-viz` uses `resvg` (without default
  features, with text support and the PNG encoder) behind its default feature `png`;
  `--no-default-features` builds an SVG-only visualizer and must stay building, tested and clippy
  clean. Unicode identifiers use `char::is_alphabetic`/`is_alphanumeric`, protobuf is the own codec,
  random numbers come from an own small PRNG. Ask before adding any other dependency. `xtask` may
  use build-time dependencies more freely. No `anyhow`, `thiserror`, `clap`, `serde`, `prost`.
- **No unsafe:** every crate has `#![forbid(unsafe_code)]`. The ported `getopt.rs` uses
  `unwrap_unchecked`; it is rewritten without it.
- **No panics on input:** libraries report problems as `Diagnostic`s or `Result` errors, never by
  `unwrap`, `expect`, unchecked indexing, arithmetic overflow or `unreachable!` on paths reachable
  from input. This covers `.sinnd` text, ONNX files and command-line values. Recursion is bounded:
  parser nesting depth, layer recursion during elaboration (spec §5.4), `for` unroll size, total
  graph size and protobuf nesting each have a limit that reports an error. Static integer
  arithmetic is checked `i64` and reports overflow. Keep the random input tests passing for the
  lexer, parser, formatter, elaborator, protobuf reader and ONNX importer.
- **No unwinding, no backtraces:** all profiles use `panic = "abort"`. Do not add `catch_unwind`,
  `std::backtrace` or backtrace crates.
- **Libraries do no I/O:** library crates never print, read environment variables or call
  `process::exit`. Imports are loaded through the `sinnd::modules::SourceLoader` trait; the apps
  give it the file system, tests an in-memory map. Only apps write to stdout and stderr.
- **Diagnostics:** every error and warning has a stable code (`E0001`, `W0001`, ...), a primary
  span and optional labels, notes and a help line. Messages are lower case without a final period,
  in the style of the spec (*"shapes [N,D] * [N,D] are not matmul-compatible; use `.*` for
  elementwise multiplication"*). Never renumber or reuse a code. Every code is listed in
  `doc/sinnd-diagnostics.md` and has a test that triggers it.
- **Interop by annotation:** the ONNX mapping of an op comes from its `@onnx`/`@onnx_attr`
  annotations in `std/` (interop §2.2), not from a table in Rust. Decompositions are SiNND layers
  in `std/decomp/` (interop §4.4). Rust code only implements the mapping rules that the annotations
  cannot express, and documents each with its interop section.
- **ONNX baseline:** opset 23, IR version 11 by default (interop §1). The protobuf messages follow
  `onnx.proto` of ONNX 1.18.0; field numbers are written next to each field with the message name.
  The reader skips unknown fields; the writer writes fields in field number order.
- **Generated font data:** never edit `font_metrics.rs` or the font subset by hand; run `cargo xtask
  update-font`. The subset must cover every character the spec allows in identifiers and operators
  that the renderer may draw; the task fails on missing glyphs of its required character list.
- **Third-party notices:** list the embedded font and all runtime crates of `sinnd-viz` in
  `THIRD-PARTY-NOTICES.md`.

## Code style

- Indent with tabs (`rustfmt.toml`: `hard_tabs = true`, `max_width = 100`, edition 2024).
- Use speaking names so the code documents itself. Prefer `shape_of_value` over `sov`, and
  `Dim::Unknown` over magic values.
- Comment only what the code cannot say: non-obvious reasons, spec contracts (cite the section,
  e.g. `// spec §9.2: shapes are bound at the first application`) and ONNX quirks.
- Every file starts with a `//!` module doc that states its purpose. The ported modules
  (`text/parser.rs`, `text/charset.rs`, `text/tst.rs`, `getopt.rs`) keep their author header; update
  its `Version` date when changing them.
- Match the surrounding code's idioms and comment density.
- Errors are own enums with `Display`; no boxed `dyn Error` in library APIs.
- Prefer enums over `dyn` traits for closed sets (AST nodes, IR nodes, chart elements).
- Markdown tables: no spaces in delimiter rows, e.g. `|---|:--:|` instead of `| --- | :--: |`.
- Put logic in pure, unit-tested modules; app `main.rs` files only wire options to library calls.
- Tests that check a spec rule name the section in the test name or a comment
  (`rejects_tensor_div_tensor_8_1`).
- Never name a file `mod.rs`. A module with submodules is `name.rs` next to a `name/` directory.
- One workspace version for all crates. `CHANGELOG`: one block per release, newest first, headed
  `M.N.P (YYYY-MM-DD)` with the version of `Cargo.toml`. Below it one line per change, short and
  from the user's point of view, grouped in this order: ` - added: `, ` - changed: `,
  ` - fixed: `, ` - removed: `. New features raise the minor version, bug fixes alone the patch
  version.

## Commit messages

A commit message starts with a very short subject line naming the main change(s) in past tense (it
documents what changed, not what will change, e.g. `Added deploy build profile`), followed by a
blank line and a concise list of lines, each starting with `- ` followed by `added:`, `changed:`,
`fixed:` or `removed:`. Group the lines into blocks by prefix, strictly in this order: all
`added:` lines first, then `changed:`, then `fixed:`, then `removed:`. Never mix prefixes within a
block or repeat a block; leave out blocks without lines:

```
Short subject

- added: ...
- added: ...
- changed: ...
- fixed: ...
- removed: ...
```

Never add a `Co-Authored-By:` line or any other trailer or attribution.

## Command-line conventions

All apps parse arguments with `sinnd_cli::getopt` and share these conventions:

- `-h`/`--help` prints usage, `-V`/`--version` the workspace version.
- `-` as a file name is stdin or stdout. `-o <file>` writes the result; without it the result
  goes to stdout where that makes sense (text formats).
- Diagnostics go to stderr in the form `<file>:<line>:<col>: error[E0001]: <message>` followed by
  the source line and a caret marker. Columns count characters, not bytes.
- `-m`/`--model <name>` selects the model (spec §4); `-D <name>=<value>` supplies a hyper-parameter
  (parsed as a SiNND static expression).
- `-W error` turns warnings into errors.
- Exit codes: `0` success, `1` errors in the input, `2` invalid command line, `3` I/O failure.

App specifics:

- `sinnd-check <file>...`: validates and elaborates (the model `-m` selects, else every model of
  each file; files without models are only checked); `--dump ast|definition|graph` prints the
  intermediate form (`--detail brief|normal|full` for `definition`); `--format` prints the
  formatted file after checking that it parses to the same AST; `--rewrite <file>` (repeatable)
  checks rewrite rules and applies them to `--dump graph`.
- `sinnd-viz <file> -o <out.svg|out.png>`: `--view definition|elaborated`, `--layer <name>` for the
  definition view, `--expand <depth>`, `--direction down|right` (default `down`),
  `--theme light|dark` (default `light`), `--embed-font` (SVG), `--scale <factor>` (PNG), output
  format from the extension or `--to svg|png`, `--rewrite <file>` (repeatable) rewrites the
  elaborated view. PNG is only available with the feature `png`.
- `sinnd-onnx <in> -o <out>`: the direction comes from the input extension (`.sinnd` exports,
  `.onnx` imports). Export options follow interop: `--opset`, `--weights inputs|zeros|random`,
  `--dtype <input>=<type>`, `--real-type`, `--functions`, `--no-custom-ops`, `--drop-dropout`,
  `--dim-names unnamed|generated`, `--external-data <file>` (initializers of at least 1 KiB in a
  data file next to the model, for models beyond protobuf's 2 GiB). External data of ONNX inputs
  and checkpoints is read relative to their directory. Imports write SiNND text (stdout without
  `-o`); `--raise` raises std decompositions (interop §5.3). Options of the other direction are command-line
  warnings.

## Adding a standard library op

1. Declare the op in `std/core.sinnd` or `std/nn.sinnd` with its signature, shape rules in the body
   (spec §5.3), `param`/`state` and a docstring.
2. Add `@onnx`/`@onnx_attr` annotations. If ONNX lacks the op (or the configured opset does), add
   the decomposition layer in `std/decomp/`.
3. Tests: shape inference of the op, export of a model that uses it, import back and structural
   equality (interop §5.4), and `cargo xtask verify-onnx` on the exported model.
4. Keep spec Appendix B and the interop tables in sync.

## Adding a diagnostic

1. Take the next free code, add it to the code enum in `sinnd::diag` and to
   `doc/sinnd-diagnostics.md`.
2. Add a test whose input triggers it, with the expected rendered message as golden output.
3. If the diagnostic implements a spec rule, cite the section in the table and in the code.

## Language facts worth knowing

- Editors highlight with `sinnd::highlight`: `highlight` for a whole text, `highlight_line` line by
  line with a `LineState` (open brackets, previous token class, open string) carried between
  lines, built on `lexer::lex_line`. Both must give the same class for every byte; keep the random
  test `random_lines_highlight_like_the_whole_text` passing when changing the lexer. The lexer
  tracks the previous token as `lexer::Previous`, never by looking at the token list.
- The parser moves strings out of consumed tokens (`take_kind`) instead of cloning them; it never
  goes back to a consumed token.
- Lexing is context dependent in a few places; the lexer resolves them with the previous token:
  `:` before an identifier is a symbol only where an operand is expected (spec §3.5), numeric
  juxtaposition `2C` (binds tighter than `*`, looser than `^`), `'` is transpose only directly after
  an operand, `3.` is not a float (so `2.*x` is `2 .* x`).
- The exponent of `^` may start with a prefix operator (`2^-i`), and a juxtaposition in it belongs
  to the exponent (`2^3C` is `2^(3C)`, spec §8.3). Annotation arguments need the `(` directly
  after the name (`@hidden (a, b) = f(x)` has none, spec §13). `(T)` groups a type, `(T,)` is a
  one-element tuple type (spec §5.2). `else` must follow the `}` on the same line.
- Newlines end statements except inside open `(`/`[`, after a binary operator, comma, `=`, `->` or
  `|`, and before a line starting with `->` in a definition header (spec §3.2). The lexer tracks
  bracket depth; `{` does not suppress newlines.
- Static and tensor values share one namespace per definition (spec §6.1); the kind of an operand
  (static or tensor) decides the op of `*`, `+`, `/` without shapes (spec §8.1).
- Symbolic dimensions stay symbolic through elaboration (spec §7.4). Static control (`if`, `for`
  ranges, `param` shapes) needs concrete values; `assert` on undecidable symbolic conditions only
  warns. Undecidable symbolic equalities are accepted, optionally with a warning (spec §7.3), so
  the symbolic normal form must be sound (never prove a false equality) but need not be complete.
- `Rearrange(x, from, to)` (spec §7.5) is a builtin op, not a std definition: `sinnd::rearrange`
  reads and solves its patterns, the static semantics and the walker bind the new names of
  `from` (the patterns are no values), the graph has `NodeKind::Rearrange`, and the exporter
  lowers it in Rust. A bare name after `;` in a call is `name=name` (`Arg::Named { punned }`),
  printed back as written.
- Stable ids (spec §15.1) are part of the output contract: node names in SVG and ONNX and member
  paths of parameters derive from them, and round-trip tests compare them.
