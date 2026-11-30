# SiNND Interop — ONNX and NNEF

**Status:** Version 1.0.0 (2026-11-30)  
**Companion to:** `doc/sinnd-spec.md` (referred to as "the spec", sections as §n)

---

## 1. Scope

This document specifies how SiNND models are converted

- **to** ONNX and NNEF (*export*), and
- **from** ONNX and NNEF (*import*).

Both directions are lossy by design. SiNND has no element types and no weight
values, while ONNX and NNEF have no hyper-parameter symbols, no layer
templates and no chart hints. §7 lists what each direction loses.

Targets:

| Format | Baseline                          | Notes                                                                                                                                                                                                        |
|--------|-----------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| ONNX   | opset 23, IR version 11 (default) | opsets 18 to 23 can be configured, with the IR version of the ONNX release that introduced the opset (18: 8, 19 and 20: 9, 21 and 22: 10, 23: 11). Ops that the configured opset lacks are decomposed (§4.4) |
| NNEF   | 1.0.5 (revision 1.0.4 at minimum) | no control flow, static shapes only. 1.0.4 added `gather`, `cast`, `slice` strides and the `gelu`/`silu` definitions this mapping relies on                                                                  |

---

## 2. General principles

### 2.1 Export works on the elaborated model

Export always starts from an **elaborated** model (spec §2), with the model
selected by name and all its hyper-parameters supplied or defaulted. At that
point:

- static `if` has been resolved,
- `for` has been unrolled (both targets have no static-repeat construct),
- every static value is concrete, except **symbolic dimensions** (spec §7.4),
- all `assert`s have been checked.

### 2.2 Interop annotations

The mapping of an `op` to a target operator is not hard-coded. It is attached
to the op declaration with annotations. These never change semantics
(spec §13), so they are safe to add to any op.

```sinnd partial
@onnx("Conv")
@nnef("conv")
op Conv2d(x: [N, C, H, W]; out: int, kernel: (int, int), ...) -> (y: ...) { ... }

@onnx("DeformConv", domain="com.example", version=1)
op DeformConv2d(...) -> (...) { ... }
```

| Annotation                                                 | Meaning                                                                                                                                                                                                                                      |
|------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `@onnx(op, domain="", version=nothing)`                    | ONNX op type and domain. Default domain is the standard `ai.onnx` domain. In that domain, `version` is the opset that introduced the op: a lower configured opset uses the decomposition (§4.4). In another domain it is the domain version. |
| `@onnx_inputs(expr, ...)`                                  | the ONNX node inputs in order, see below                                                                                                                                                                                                     |
| `@onnx_attr(name=expr, ...)`                               | renames or computes ONNX attributes from hyper-parameters when the names differ                                                                                                                                                              |
| `@nnef(fragment)`                                          | NNEF operation or fragment name                                                                                                                                                                                                              |
| `@nnef_attr(name=expr, ...)`                               | same as `@onnx_attr`, for NNEF                                                                                                                                                                                                               |
| `@dtype(:int64)`                                           | element type hint on a model input (spec §13, here §2.3). Importers also use it to keep ONNX/NNEF types (§5.1)                                                                                                                               |
| `@onnx_name("x.1")`, `@onnx_name(weight="fc.weight", ...)` | the ONNX name of a model input, `param` or `state`, or (named arguments) of the params of an op call; exporters use it instead of the SiNND name or member path (§3.5)                                                                       |

The standard library (`std/`) carries these annotations for all of its ops.
An `op` without a mapping for the chosen target is exported as a **custom
op** (§4.6).

**Annotation expressions** are static expressions over the op's
hyper-parameters, its shape symbols and the `let` values of its body (spec
§5.3). `nothing` leaves an attribute out, or an optional input empty.

**Node inputs.** Without `@onnx_inputs`, the node inputs are the tensor
inputs in signature order (an absent optional input stays empty), then the
`param`s and `state`s in declaration order. `@onnx_inputs(...)` lists them
explicitly: the name of a tensor input, `param` or `state` (empty if absent or
not declared in an active branch), `nothing` for an empty input, or a static
expression. Static values become constant tensors: `int` → `int64`, `float`
→ the real type, `bool` → `bool`; scalars have rank 0, tuples and shapes
rank 1. Symbolic dims in them become run-time shape computations (§3.3), and
`_` in a `Reshape` shape becomes `-1`.

**Attributes.** Without `@onnx_attr`, every hyper-parameter that
`@onnx_inputs` does not use becomes an attribute of the same name. With
`@onnx_attr`, exactly the listed attributes are written. Argument names may be
keywords (`group=groups`, spec §9.1). Conversions follow §4.5.

### 2.3 Element types

SiNND tensors have no element type (spec §1.2), but both targets need one.
Exporters assign types with a **dtype policy**:

1. **Model inputs** get their type, in order of priority, from (a) a per-input
   override in the export configuration (e.g. `tokens=int64`), (b) a
   `@dtype(:int64)` annotation on the input in the `.sinnd` file (spec §13), or
   (c) the default `float32`.
2. **Parameters and state** get the configured *real type*, `float32` by
   default.
3. **Op outputs** follow the target's own type rules. For example, ONNX
   `Equal` produces `bool`, `ArgMax` produces `int64`, and `Add` keeps its
   input type.
4. **Constructors** (`zeros`, `ones`, `full`, `const`) take their type from the
   static fill value: `bool` becomes `bool`, `float` becomes the real type, and
   `int` becomes the *index type* (`int64`) when every consumer requires
   indices and the real type otherwise.
5. **Static scalars** used as tensors (spec §8.5), and the scalar values of
   `@onnx_inputs`, take the element type of the other inputs of their
   consumer: in `tok .== eos` with an `int64` `tok`, `eos` is `int64`; in
   `x .* 2`, `2` is the real type. An input of a fixed type (indices, a
   condition) gets that type. A static `float` that is no integer never takes
   an integer type; the partners are cast instead. Without typed partners,
   rule 4 applies.
6. Where two inputs of one op disagree, the exporter inserts a `Cast` (ONNX)
   or `cast` (NNEF) to the type the op requires, and reports a warning. The
   joined type is the first float type among the inputs, else the first
   integer type, else `bool`. Casts of values that a std decomposition
   (§4.4) computes itself are by design and not reported, nor are the casts
   of boolean reductions (`All`, `Any`), which run on integers; casts of the
   values a decomposition gets from its caller are reported. NNEF only
   distinguishes `scalar`, `integer` and `logical`.

Apart from the optional `@dtype` hints on model inputs, the policy is a tool
setting. `@dtype` is a hint only: SiNND tools never check element types.

---

## 3. Structural mapping

### 3.1 Definitions and values

| SiNND                                | ONNX                                                           | NNEF                                     |
|--------------------------------------|----------------------------------------------------------------|------------------------------------------|
| selected `model`                     | main `GraphProto`                                              | `graph`                                  |
| `layer` (called)                     | model-local `FunctionProto` (domain `sinnd.local`), or inlined | compound `fragment`, or inlined          |
| `op` with `@onnx` / `@nnef`          | node of that op type                                           | invocation of that operation             |
| `op` without mapping                 | custom-domain node (§4.6)                                      | fragment declaration without body (§4.6) |
| model tensor input                   | graph input                                                    | `external`                               |
| model output                         | graph output                                                   | graph result                             |
| `param`                              | initializer, or graph input (§3.4)                             | `variable` with `label` = member path    |
| `state`                              | initializer                                                    | `variable`                               |
| static scalar in a tensor expression | `Constant` node or initializer                                 | literal operand                          |
| `const(...)`                         | `Constant` node                                                | `constant`                               |
| hyper-parameter                      | node attribute (after elaboration)                             | operation attribute                      |

**Layer functions vs. inlining.** By default layers are **inlined**, which is
the most compatible option. With `functions=true`, each distinct elaborated
layer instantiation becomes one ONNX function or NNEF fragment.
Instantiations with different hyper-parameter values are distinct functions
(name suffix `Block__heads8_causal1`; a layer value is named after its
layer, `actGELU`). Instantiations with equal hyper-parameters but different
bodies (e.g. other concrete input dims or element types) get the suffixes
`__2`, `__3`, ...

ONNX functions have no initializers and cannot use values of the calling
graph:

- The `param`s and `state`s a layer uses (its own and those of shared
  instances it calls) are extra function inputs after the tensor inputs,
  named by their member path relative to the layer instance (§3.6).
- Symbolic dims needed at run time (§3.3) are computed from the function's
  own tensor inputs. A layer whose body cannot be expressed this way is
  inlined instead.
- Names inside a function are the stable ids relative to the layer call
  (`Block/Linear/y`), so equal instantiations give equal bodies.

NNEF restrictions on fragments (NNEF §3.3.2):

- `variable` and `external` must not be used inside a fragment, only in the
  graph body. Layers that own a `param` or `state`, directly or through a
  nested instance, are therefore always inlined into the graph.
- Fragment bodies are written as plain invocations only, so the file needs
  just `extension KHR_enable_fragment_definitions;`. Bodies with operator
  expressions would also need `KHR_enable_operator_expressions`.
- A fragment must have at least one result, and every result must be a
  tensor.

### 3.2 Control flow

| SiNND       | ONNX                                 | NNEF                        |
|-------------|--------------------------------------|-----------------------------|
| static `if` | resolved during elaboration          | resolved during elaboration |
| `for`       | unrolled                             | unrolled                    |
| `cond`      | `If`                                 | **not exportable** (error)  |
| `scan`      | `Scan`                               | **not exportable** (error)  |
| `while`     | `Loop`                               | **not exportable** (error)  |
| `group`     | node name prefix and metadata (§3.5) | dropped                     |

**`cond` → `If`.** Each branch becomes a subgraph. Values visible after the
`cond` (spec §12.3) become the `If` outputs, in order of first binding. A
branch that does not rebind a value outputs it through `Identity`.

**`scan` → `Scan`.**
- Scanned sequences become scan inputs, with `scan_input_axes` set from `axis`.
- Carried values become state variables. Their initial values are the values
  bound before the loop.
- `yield`ed values become scan outputs, with `scan_output_axes` = `axis`.
- `reverse=true` sets both `scan_input_directions` and
  `scan_output_directions` to `1`. This keeps outputs at their original
  positions, as spec §12.6 requires.
- The body is one subgraph, so parameters used inside it are shared, as spec
  §12.4 requires.

**`while` → `Loop`.**
- `max` becomes the trip-count input `M`. Without `max`, `M` is left empty.
- The condition is evaluated once before the loop and as the body's
  condition output at the end of each iteration. SiNND's "test before each
  iteration" (spec §12.7) maps to exactly this.
- Carried values become loop-carried dependencies.
- `yield`ed values become scan outputs. ONNX stacks them along a new leading
  axis (`[iterations, ...]`). For `axis != 0`, the exporter appends a
  `Transpose`.

### 3.3 Shapes

| SiNND dimension                     | ONNX `TensorShapeProto`                                                                                                                                                                  | NNEF                                         |
|-------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|----------------------------------------------|
| concrete (`224`)                    | `dim_value`                                                                                                                                                                              | integer                                      |
| symbolic (`N`, `T`)                 | `dim_param` with the symbol name (`N`)                                                                                                                                                   | **must be concrete** (error unless supplied) |
| symbolic expression (`2C`, `H / 2`) | unnamed dim by default, or (configurable) a generated identifier such as `H_div_2`. `dim_param` should be a C90 identifier (ONNX IR.md), so expression strings like `"H/2"` are not used | must be concrete                             |
| unknown (`_`)                       | dim with neither `dim_value` nor `dim_param`                                                                                                                                             | must be concrete                             |
| unknown rank (`[S...]` or no shape) | no `shape` field; an error for model inputs and outputs, whose `ValueInfoProto` needs a `shape` (`onnx.checker`)                                                                         | must be concrete                             |

Generated `dim_param`s spell the operators of the expression as words and
join the parts with `_`: `H / 2` is `H_div_2`, `N + 1` is `N_plus_1`,
`2C` is `dim_2_mul_C` (a name that would start with a digit gets the prefix
`dim_`); the words are `plus`, `minus`, `mul`, `div`, `floordiv` (`÷`), `mod`
and `pow`, and other characters that are no letters or digits become `_`.

**Symbolic dims as values** (spec §7.4) become runtime shape computations in
ONNX: `Shape` of the tensor that bound the symbol, then `Gather` of the axis.
Expressions become `Mul`/`Add`/`Div`/... on `int64` scalars, and dims are
assembled with `Concat` where a shape tensor is needed. A polynomial with
rational coefficients (spec §7.4) is computed as an integer polynomial
divided by the common denominator; `÷`, `cdiv` and `%` are floored with
`Mod` (`a ÷ b` is `(a - a % b) / b`). Examples:

| SiNND | ONNX |
|-------|------|
| `zeros([N, H])` | `ConstantOfShape(Concat(Gather(Shape(x), 0), [H]))` |
| `Reshape(x, [N, T, heads, Dh])` | `Reshape(x, Concat(...))` (with `allowzero=0` and no literal `0` dims; otherwise `allowzero=1`) |
| `pos[0:T, :]` | `Slice(pos, starts=[0], ends=Gather(Shape(x), 1), axes=[0])` |

NNEF has no runtime shapes, so every symbolic dim must be given a concrete
value in the export configuration (e.g. `N=1, T=128`). Extents of NNEF
`external` tensors must be strictly positive. In NNEF `reshape`, `0` means
"copy the input extent", so a SiNND zero-size dim cannot be exported there.

### 3.4 Parameters and weights

SiNND has no weight values (spec §1.2). The exporter offers three modes:

| Mode                                | ONNX                                                                                                      | NNEF                                                         |
|-------------------------------------|-----------------------------------------------------------------------------------------------------------|--------------------------------------------------------------|
| `weights=inputs` (default for ONNX) | each `param` becomes a graph input with type and shape                                                    | not available                                                |
| `weights=zeros` / `weights=random`  | initializers with generated data                                                                          | `.dat` files with generated data (default for NNEF: `zeros`) |
| `weights=<file>`                    | initializers loaded from a checkpoint file, keyed by ONNX name (member path, §3.6, or `@onnx_name`, §3.5) | `.dat` files from that checkpoint                            |

A **checkpoint file** is a safetensors file (`.safetensors`) or an ONNX model
(`.onnx`, its main graph's initializers); the extension gives the format.
Every `param` and `state` reads the tensor named like its ONNX name:

- The dims must equal the declared shape. Float data of another float
  element type (`float16`, `bfloat16`, `float`, `double`) is converted to the
  real type of the export, with a warning; other element types must be the
  real type.
- A missing `param` is an error. A missing `state` gets zeros, with a
  warning.
- Tensors that no `param` or `state` reads are reported in one warning.
- Tensors whose data cannot be used (data in external files, element types
  ONNX initializers cannot hold) are errors only where they are read.

So an imported ONNX model can be edited in SiNND and exported again with its
original weights (its `@onnx_name`s keep the names).

`@init(...)` hints may be used by `weights=random`. Unknown hints fall back to
the tool's default initializer.

`state` is always exported as an initializer or variable (never as an input),
with `zeros` as the default data.

`weights=random` (the SiNND tools) draws every tensor from its own stream of
an own deterministic PRNG, seeded by the configured seed (default 0) and the
member path, so the data is the same on every platform and does not depend on
other parameters. Hints: `@init(:zeros)`, `@init(:ones)`,
`@init(:normal, mean=0.0, std=0.02)` and `@init(:uniform, low=-0.05,
high=0.05)` (the named arguments are optional and show their defaults). The
default initializer is `:normal` for a `param` and `:zeros` for a `state`.

### 3.5 Names, docs and annotations

- **Node names** use the stable ids of spec §15.1 (`ResNet18/Stem/x#2`). In
  ONNX, `/` is kept. In NNEF, ids are sanitized to identifiers (`/` and `#`
  become `_`).
- **Value names** are the same ids with the output name appended for
  multi-output nodes (`Encoder/for[3]/Block/LSTMCell:h`). In ONNX, model
  inputs and outputs are named as in SiNND (`tokens`, `logits`), and every
  `param` and `state` by its member path (§3.6, `blocks[3].attn.weight`). An
  output named like a model input (`x = f(x)`) keeps the stable id of its
  value. Helper values and nodes of the exporter (constants, casts, run-time
  dims) contain a `~`, which no stable id does, and repeated names get a
  suffix `~2`, `~3`, ...
- **`@onnx_name`** (spec §13) gives a model input, `param` or `state` its
  ONNX name, and on an op call (with named arguments) the names of the
  call's params, instead of the SiNND name or member path. Importers write
  it where the SiNND names cannot reproduce the ONNX names (a flat import has
  no instance hierarchy), so a re-export of an import has the original names.
  It is no metadata. A name already taken gets the suffix `~2`, ...
- **Docstrings** go to `doc_string` on the model graph, functions and nodes.
  NNEF has no doc strings, so they are written as comments.
- **Annotations and groups** go to `metadata_props` on the node, keyed
  `sinnd.<name>`, e.g. `sinnd.label`, `sinnd.group = "Stem"` (nested groups
  joined with `/`). A single string argument is written as it is, other
  arguments as SiNND values (`low=0.0, high=1.0`). Node-level
  `metadata_props` needs IR version 10 or later (opset 21+). For older targets
  they are written into `doc_string` as lines `sinnd.<name>: <value>`.
  Annotations of IR nodes that give no ONNX node of their own (inlined layers,
  groups, clusters, `for`, model inputs) go to the model's `metadata_props`,
  keyed `sinnd.<name>:<stable id>` (in a function: to its `metadata_props`).
  `@dtype` is expressed by the element type. They are dropped for NNEF.
- **State.** A `state` that is no op call's state (declared in a layer or
  model body) is marked by the model's `metadata_props` key
  `sinnd.state:<name>` with an empty value, `<name>` being its ONNX name, so
  that an import declares it as `state` again (§5.1).
- **NNEF comments** use `#`.

### 3.6 Member paths

A parameter's **member path** is its canonical name for checkpoints and for
round-trips: the chain of instance names from the model down to the `param`,
then `.` and the parameter name. The path of an instance is its stable id
relative to the enclosing instance (spec §15.1), with segments joined by `/`;
a `let`-bound instance is written `.name` instead of `/name` (`name[i]` for an
element of an instance tuple), and the leading `.` or `/` is dropped.
Parameters of the model body are their bare names.

```
pos                                 # param of the model body
embed.weight                        # let-bound
blocks[3].attn.weight               # instance tuple (spec §12.5)
for[2]/Block/Linear#2.weight        # anonymous instance inside an unrolled for
Stem/Conv2d.weight                  # anonymous instance inside a group
for[2]/Block.attn.weight            # let-bound inside an anonymous instance
enc/Linear#2.weight                 # anonymous inside a let-bound instance
```

NNEF `variable` labels may only contain `[A-Za-z0-9_\-./\\]`. Member paths are
therefore sanitized for NNEF: `[i]` becomes `.i` and `#n` becomes `_n`
(`blocks.3.attn.weight`, `for.2/Block/Linear_2.weight`). Importers reverse
this mapping where it is unambiguous.

---

## 4. Operator mapping (export)

`—` means there is no direct operator: the exporter uses the decomposition in
§4.4, or a custom op (§4.6).

### 4.1 Operators (spec §8)

| SiNND                         | `std.core` op              | ONNX                                                              | NNEF                                         |
|-------------------------------|----------------------------|-------------------------------------------------------------------|----------------------------------------------|
| `a * b` (tensor·tensor)       | `MatMul`                   | `MatMul`                                                          | `matmul`                                     |
| `a * s`, `a / s`              | `Mul`, `Div` with constant | `Mul`, `Div`                                                      | `mul`, `div`                                 |
| `a .* b`, `a ⊙ b`             | `Mul`                      | `Mul`                                                             | `mul`                                        |
| `a + b`, `a .+ b`             | `Add`                      | `Add`                                                             | `add`                                        |
| `a - b`, `a .- b`             | `Sub`                      | `Sub`                                                             | `sub`                                        |
| `a ./ b`                      | `Div`                      | `Div`                                                             | `div`                                        |
| `a .^ b`                      | `Pow`                      | `Pow`                                                             | `pow`                                        |
| `-a`                          | `Neg`                      | `Neg`                                                             | `neg`                                        |
| `a'`                          | `Transpose`                | `Transpose` (perm swaps the last two axes; rank must be known)    | `transpose` (same requirement)               |
| `√a`                          | `sqrt`                     | `Sqrt`                                                            | `sqrt`                                       |
| `.==` `.!=`                   | `Equal` `NotEqual`         | `Equal`, `Not(Equal)`                                             | `eq`, `ne`                                   |
| `.<` `.<=` `.>` `.>=`         | `Less` ...                 | `Less`, `LessOrEqual`, `Greater`, `GreaterOrEqual`                | `lt`, `le`, `gt`, `ge`                       |
| `!a`, `.&`, `.\|`             | `Not` `And` `Or`           | `Not`, `And`, `Or`                                                | `not`, `and`, `or`                           |
| indexing / slicing (spec §11) | `Slice` (+ `Squeeze`)      | `Slice` (`end` → `INT64_MAX`), then `Squeeze` for integer indices | `slice` (steps via `stride`), then `squeeze` |

**Broadcasting.** ONNX broadcasting follows NumPy rules and matches the dotted
operators directly. NNEF treats missing dims as *trailing* singleton dims
(NNEF §2.2), so operands of different rank line up from the first axis. That
is the reverse of NumPy's alignment from the last axis. The exporter therefore
always `unsqueeze`s leading axes of the lower-rank operand until the ranks
are equal, and never relies on NNEF's implicit rank extension. That needs the
ranks to be known.

**Undotted `+`/`-`** have equal shapes by contract, so no broadcasting is
involved.

### 4.2 `std.core`

| SiNND                                   | ONNX                                                | NNEF                                           |
|-----------------------------------------|-----------------------------------------------------|------------------------------------------------|
| `exp log sqrt abs sin cos tanh sigmoid` | `Exp Log Sqrt Abs Sin Cos Tanh Sigmoid`             | `exp log sqrt abs sin cos tanh sigmoid`        |
| `Erf`                                   | `Erf`                                               | —                                              |
| `min`, `max` (elementwise)              | `Min`, `Max`                                        | `min`, `max`                                   |
| `zeros`, `ones`, `full`                 | `ConstantOfShape` (or `Constant` if fully concrete) | `constant`                                     |
| `zeros_like`, `ones_like`               | `ConstantOfShape(Shape(x))`                         | `constant` with the input's concrete shape     |
| `arange`                                | `Range`                                             | —                                              |
| `const`                                 | `Constant`                                          | `constant`                                     |
| `Reshape`                               | `Reshape` (`_` → `-1`)                              | `reshape` (`_` → `-1`)                         |
| `Permute`                               | `Transpose`                                         | `transpose`                                    |
| `Flatten`                               | `Flatten` or `Reshape`                              | `reshape`                                      |
| `Squeeze`, `Unsqueeze`                  | `Squeeze`, `Unsqueeze`                              | `squeeze`, `unsqueeze`                         |
| `Expand`                                | `Expand`                                            | — (`tile` when concrete)                       |
| `Concat`, `Stack`, `Split`              | `Concat`, `Unsqueeze`+`Concat`, `Split`             | `concat`, `stack`, `split`                     |
| `Slice`, `Gather`                       | `Slice`, `Gather`                                   | `slice`, `gather`                              |
| `Shape`                                 | `Shape`                                             | — (shapes are static)                          |
| `Where`                                 | `Where`                                             | `select`                                       |
| `Trilu`                                 | `Trilu`                                             | —                                              |
| `Sum Mean Max Min`                      | `ReduceSum ReduceMean ReduceMax ReduceMin`          | `sum_reduce mean_reduce max_reduce min_reduce` |
| `ArgMax`, `ArgMin`                      | `ArgMax`, `ArgMin`                                  | `argmax_reduce`, `argmin_reduce`               |
| `All`, `Any`                            | `Cast`+`ReduceMin` / `ReduceMax`                    | `all_reduce`, `any_reduce`                     |
| `Identity`                              | `Identity`                                          | `copy`                                         |

### 4.3 `std.nn`

| SiNND                            | ONNX                                                                                                                                                                                                                                                | NNEF                                                                                                                                   |
|----------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------|
| `Linear`                         | `MatMul` + `Add`                                                                                                                                                                                                                                    | `linear` (rank 2; the weight is transposed if NNEF's filter layout requires it), else `matmul` + `add`                                 |
| `Embedding`                      | `Gather(weight, tokens)`                                                                                                                                                                                                                            | `gather(weight, tokens, axis = 0)`                                                                                                     |
| `Conv1d/2d/3d`                   | `Conv`                                                                                                                                                                                                                                              | `conv`                                                                                                                                 |
| `ConvTranspose2d`                | `ConvTranspose`                                                                                                                                                                                                                                     | `deconv`                                                                                                                               |
| `MaxPool2d`, `AvgPool2d`         | `MaxPool`, `AveragePool`                                                                                                                                                                                                                            | `max_pool`, `avg_pool`                                                                                                                 |
| `GlobalAvgPool2d`                | `ReduceMean` over the spatial axes (decomposition, SiNND returns `[N, C]`)                                                                                                                                                                          | `mean_reduce` over spatial axes + `reshape`                                                                                            |
| `Pad`                            | `Pad`                                                                                                                                                                                                                                               | `pad`                                                                                                                                  |
| `Resize`                         | `Resize`                                                                                                                                                                                                                                            | `multilinear_upsample` / `nearest_upsample` (integer factors only)                                                                     |
| `BatchNorm`                      | `BatchNormalization`                                                                                                                                                                                                                                | `batch_normalization`                                                                                                                  |
| `LayerNorm`                      | `LayerNormalization`                                                                                                                                                                                                                                | —                                                                                                                                      |
| `GroupNorm`                      | `GroupNormalization`                                                                                                                                                                                                                                | —                                                                                                                                      |
| `RMSNorm`                        | `RMSNormalization` (opset 23; decomposed for lower opsets)                                                                                                                                                                                          | —                                                                                                                                      |
| `ReLU`, `LeakyReLU`              | `Relu`, `LeakyRelu`                                                                                                                                                                                                                                 | `relu`, `leaky_relu`                                                                                                                   |
| `GELU`                           | `Gelu`                                                                                                                                                                                                                                              | `gelu` (NNEF defines it as the approximation `x * sigmoid(1.702 * x)` and has no `erf`, so the exporter warns about the inexact match) |
| `SiLU`                           | `Mul(x, Sigmoid(x))`                                                                                                                                                                                                                                | `silu`                                                                                                                                 |
| `Sigmoid`, `Tanh`                | `Sigmoid`, `Tanh`                                                                                                                                                                                                                                   | `sigmoid`, `tanh`                                                                                                                      |
| `Softmax`, `LogSoftmax`          | `Softmax`, `LogSoftmax`                                                                                                                                                                                                                             | `softmax`, `log(softmax)`                                                                                                              |
| `Dropout`                        | `Dropout` (or omitted, configurable)                                                                                                                                                                                                                | omitted                                                                                                                                |
| `MultiHeadAttention`             | a `layer`: four `Linear` projections around `ScaledDotProductAttention`                                                                                                                                                                             | its parts                                                                                                                              |
| `ScaledDotProductAttention`      | `Attention` (opset 23; decomposed for lower opsets)                                                                                                                                                                                                 | —                                                                                                                                      |
| `CausalMask`                     | `Trilu` of a `-inf` `ConstantOfShape` (decomposition), or `Constant` when the sizes are concrete                                                                                                                                                    | `constant`                                                                                                                             |
| `RNN`, `GRU`, `LSTM`             | `RNN`, `GRU`, `LSTM` (weights re-packed into ONNX gate order and direction axis, one bias `B` from both biases; `layout=0`, so `x` and `Y` are transposed between `[N, T, ...]` and `[T, N, ...]` and the states get and lose their direction axis) | —                                                                                                                                      |
| `RNNCell`, `GRUCell`, `LSTMCell` | —                                                                                                                                                                                                                                                   | —                                                                                                                                      |

### 4.4 Decomposition

When a target has no direct operator (`—`), or the configured opset is too
old, the exporter:

1. uses the op's **body**, if the op is backed by a SiNND `layer` of the same
   name in `std/decomp/` (e.g. `LayerNorm` written with `Mean`, `Sub`,
   `Sqrt`, ...), and exports that recursively;
2. otherwise exports a custom op (§4.6) and reports a warning.

Recurrent cells (`LSTMCell` etc.) always decompose into primitives. Recurrent
sequence layers decompose into `scan` + cell, which needs ONNX.

### 4.5 Hyper-parameter conversion

- `bool` becomes an integer attribute `0` or `1`.
- Tuples become integer, float or string list attributes.
- Symbols become string attributes (`:same` → `"SAME_UPPER"` via
  `@onnx_attr` where ONNX names differ).
- `pad=(p0, p1)` style values are expanded to the target's begin/end layout
  (`pads=[p0, p1, p0, p1]` for ONNX).
- Axis values are passed through, since SiNND and both targets use 0-based
  axes with negative indices counted from the end.

### 4.6 Custom ops

- **ONNX:** a node in the domain from `@onnx(domain=...)`, or `sinnd.custom` by
  default, with op type = SiNND op name and hyper-parameters as attributes.
  The model's `opset_import` lists the domain.
- **NNEF:** a fragment declaration without body, with its signature generated
  from the SiNND signature. The output file then needs
  `extension KHR_enable_fragment_definitions;`.

---

## 5. Import

### 5.1 ONNX → SiNND

| ONNX                                                                                                                      | SiNND                                                                                                                    |
|---------------------------------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------|
| main graph                                                                                                                | `model` named after the graph (sanitized), or `Imported`                                                                 |
| graph input that is not an initializer                                                                                    | tensor input, with shape from `TensorShapeProto`                                                                         |
| initializer or graph input read only at the `param`/`state` slots of one op call (per the op's interop annotations, §2.2) | `param` or `state` of that call, with `@onnx_name`                                                                       |
| other float initializer                                                                                                   | `param` of the model, `state` if the model metadata `sinnd.state:<name>` names it (§3.5)                                 |
| other initializer (running statistics, lookup tables, ...)                                                                | `state` of the model                                                                                                     |
| initializer read only as a static value (shapes, axes)                                                                    | folded into the value, no declaration                                                                                    |
| `Constant`                                                                                                                | a literal where it is read if it is a scalar, `const(...)` with at most 16 values, else `state` with `@note("constant")` |
| node with a known op (§4)                                                                                                 | call of the SiNND op                                                                                                     |
| node with an unknown op                                                                                                   | call of a generated `op` declaration, with signature inferred from the node's inputs, outputs and attributes (warning)   |
| `Cast`, `CastLike`                                                                                                        | dropped (SiNND tensors have no element type)                                                                             |
| model-local function                                                                                                      | `layer` (its inputs are tensor inputs, its attributes are not supported)                                                 |
| `If`, `Scan`, `Loop`                                                                                                      | `cond`, `scan`, `while`                                                                                                  |
| `dim_param`                                                                                                               | shape symbol (sanitized to an identifier)                                                                                |
| `doc_string`                                                                                                              | docstring                                                                                                                |
| `metadata_props` `sinnd.*`                                                                                                | the corresponding annotation; `sinnd.group` becomes a `group`                                                            |
| element type                                                                                                              | kept as `@dtype` on model inputs other than `float`, dropped elsewhere                                                   |
| initializer data                                                                                                          | dropped (SiNND has no weights), except where read as a static value                                                      |
| names that are no identifiers or that member paths do not reproduce                                                       | sanitized names, with `@onnx_name` (§3.5)                                                                                |

**Known ops.** A node maps to the first std op with its operator (`@onnx`)
whose annotations give it back: its hyper-parameters are solved from the
attributes and static inputs (inverting `@onnx_attr` and `@onnx_inputs`
expressions), the call is elaborated, and the annotations evaluated forward
must give the node's attributes and static inputs, with absent ONNX
attributes at their ONNX defaults. Otherwise the node is a generated op.
Hyper-parameters equal to their defaults are left out.

**Static values.** Op inputs that SiNND takes as static values (`Reshape`
shapes, `Squeeze` axes, slice bounds, ...) must be known at import time:
constants, small initializers and the run-time dim computations of §3.3
(`Shape`, `Gather`, `Concat`, `int64` arithmetic) are computed with the
symbolic dims of the known shapes. `Slice` with such bounds, then `Squeeze` of
single elements, is indexing (§4.1). Rules the annotations cannot express are
read backwards: `ConstantOfShape(Shape(x))` filled with 0 or 1 is
`zeros_like`/`ones_like` (§4.2), and `RNN`, `GRU` and `LSTM` with the
re-packing of §4.3 are the std layers.

**Control flow.** The values a subgraph reads from the graphs around it are
seen by their names. An `else` branch that is a single `If` is `else cond`.
A `Scan` must scan every sequence along one axis in one direction. The
condition of a `Loop` becomes the `while` condition: the body's condition
output as an expression over the carried values; the condition given to the
`Loop` must be the same expression over the initial values, the trip count
`M` must be known at import time (`max`), and the body must not read the
iteration number. A `Transpose` that moves the stacked axis of a `Loop`
result to `a` is `axis=a` (§3.2).

**Readable names.** Values take the last segment of their ONNX names
(without the `#n` of stable ids); a value named after its op that only one
node reads takes the name of that node's result, so chains rebind one name
(§5.3). Shapes that SiNND cannot infer but the ONNX model declares are
written as shape-annotated bindings (spec §6.3).

### 5.2 NNEF → SiNND

| NNEF                              | SiNND                            |
|-----------------------------------|----------------------------------|
| `graph`                           | `model`                          |
| `external`                        | tensor input                     |
| `variable`                        | `param`, named after its `label` |
| compound `fragment`               | `layer`                          |
| fragment declaration without body | `op`                             |
| `constant`                        | `const(...)`                     |
| operation invocation              | call of the mapped SiNND op      |

### 5.3 Raising

Imported graphs are flat. An importer **may** raise known patterns to
higher-level layers, e.g. `MatMul` + `Add` with a 2-D initializer becomes
`Linear`, and `Mul(x, Sigmoid(x))` becomes `SiLU`. Raising is optional and
must preserve semantics. Tools mark raised nodes with `@note("raised")`.

The SiNND importer raises (with `--raise`) exactly the decompositions of
§4.4: the layers of `std/decomp/` are the patterns. A layer body is matched
backwards from the node of its first output, solving its hyper-parameters;
the layer is then elaborated with them and must equal the matched nodes node
by node, no inner value may be read elsewhere, and the weights must be free
initializers or inputs that only the matched nodes read. Larger patterns are
tried first, and passes repeat, so patterns that use raised ops (attention
with `CausalMask`) match too. `All` and `Any` equal `Min` and `Max` up to
element types; they are raised only between the casts the exporter writes
(§2.3). Layers with loops (`Stack`) are not raised.

Rebinding (spec §6.2) makes imported code readable: a chain of single-use
values is emitted as repeated bindings of one name (`x = ...`, `x = ...`)
instead of one name per ONNX value.

### 5.4 Round-trip guarantee

Import of an exported model must produce a model that is **structurally
equal** to the elaborated original: same nodes, same edges, same shapes where
known, and the same member paths for parameters. It does not have to be
textually equal (unrolled `for` stays unrolled, inlined layers stay inlined
unless functions were exported). The member paths of a flat import are kept
with `@onnx_name` (§3.5): the names its re-export gives equal those of the
original. Ops with the same ONNX operator are not told apart (`Permute` with
the perm of `'` imports as `'`), and decomposed ops come back as such unless
raised (§5.3).

The SiNND tools check this on ONNX: the export of the import, with the same
options, equals the export of the original up to the names of nodes and of
values other than graph inputs, outputs and initializers (same opsets, graph
inputs, outputs and initializers with names, element types and shapes, the
same operators with the same attributes and the same wiring, also in
subgraphs and functions). Weight data is not compared, since an import drops
it.

Known limits of the SiNND importer for ONNX models of other tools: graph
output names that are no identifiers are sanitized (`@onnx_name` does not
apply to outputs), and layers imported from functions take the weights as
tensor inputs, since function inputs carry no `param` information.

---

## 6. Validation

An exporter must report an error, not silently degrade, when:

- the target cannot express a construct (`cond`/`scan`/`while`, or symbolic
  dims, for NNEF),
- a rank needed for `'`, broadcasting alignment or `Transpose` is unknown, or
  the rank of a model input or output (ONNX, §3.3),
- an attribute needs a concrete value, or a dim needed at run time has no
  tensor that has it as a dim (§3.3),
- a decomposition is missing and custom ops are disabled.

It reports a warning when it inserts `Cast`s (§2.3), exports a custom op, or
drops annotations.

---

## 7. What is lost

| Direction    | Lost information                                                                                                                                                                             |
|--------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| SiNND → ONNX | layer templates and hyper-parameter symbols (only elaborated values remain), `for` structure (unrolled), static `if` alternatives, shape expressions (unnamed dims or generated identifiers) |
| SiNND → NNEF | everything above, plus control flow and symbolic dims (not exportable), annotations, exact `GELU` (approximated), and docs (written as comments only)                                        |
| ONNX → SiNND | element types (except `@dtype` on model inputs), weight values, node-level details without a SiNND hyper-parameter                                                                           |
| NNEF → SiNND | element types, weight values, quantization info                                                                                                                                              |

---

## 8. Decisions

| Topic         | Decision                                                                                   |
|---------------|--------------------------------------------------------------------------------------------|
| Element types | Tool-side dtype policy, plus optional `@dtype` hints on model inputs (§2.3)                |
| ONNX baseline | Opset 23 by default. Lower opsets are configurable and decompose what they lack (§1, §4.4) |
| ONNX weights  | `weights=inputs` by default: params become graph inputs (§3.4)                             |
| NNEF weights  | `weights=zeros` by default (§3.4)                                                          |
| Layers        | Inlined by default. Optional ONNX functions / NNEF fragments (§3.1)                        |
| Checkpoints   | safetensors files or the initializers of an ONNX model, by ONNX name (§3.4)                |

Open questions: none at the moment.
