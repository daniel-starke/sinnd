# SiNND — Simple Neural Network Definition

**Status:** Version 1.2.0 (2026-12-24)  
**File extension:** `.sinnd` (UTF-8)

---

## 1. Introduction

SiNND is a mid-level, human-oriented language for describing neural network
models. It borrows the graph semantics of ONNX and the textual approach of NNEF,
but optimizes for the *reader* instead of a runtime.

### 1.1 Goals

- **Readable**: a model description should read like the pseudo-code in a paper.
- **Expressive**: complex architectures, custom layer types, repeated sub-graphs,
  recurrence and data-dependent control flow.
- **Tool-friendly**: trivially transformable into a visual chart (hierarchical
  graph) and into implementation skeletons (classes/stubs) for software targets.
- **Optionally precise**: tensor shapes may be declared, checked and inferred,
  but are never required.

### 1.2 Non-goals

- **Tensor element types and quantization**: there are no `float32`, `int8`,
  `bool` tensors, scales, or zero points. Tensors carry no element type at all.
  These are implementation details. (Static values, by contrast, are strictly
  typed. See §5.2.)
- **Weights and initialization**: SiNND describes *structure*, not trained
  values. Initializers can be attached as annotations (§13), but they are not
  standardized.
- **Training vs. inference modes**: ops such as `Dropout` or `BatchNorm` are
  mode-agnostic; the implementation decides their behavior.
- **Execution details**: memory layout, devices and scheduling are out of scope.
- **Interop mapping**: conversion to and from ONNX/NNEF is specified separately
  in `doc/sinnd-interop.md`.

### 1.3 A first look

```sinnd
import std.nn

layer Block(x: [N, T, D]; heads: int, act: layer = GELU) -> (y: [N, T, D]) {
    """Pre-norm transformer block."""
    x = x + MultiHeadAttention(LayerNorm(x), heads=heads)
    y = x + MLP(LayerNorm(x), hidden=4D, act=act)
}

model Encoder(@dtype(:int64) tokens: [N, T]; vocab: int = 32000, dim: int = 512, depth: int = 6)
    -> (h: [N, T, dim]) {
    """Stack of `depth` transformer blocks on top of a token embedding."""
    x = Embedding(tokens, num=vocab, dim=dim)
    for i in 0:depth {
        x = Block(x, heads=8)
    }
    h = LayerNorm(x)
}
```

---

## 2. Concepts

| Concept             | Meaning                                                                                                                                                           |
|---------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| **op**              | Atomic operation. It has a signature and may declare parameters, but has no body graph. It is implemented outside SiNND, and skeleton export emits a stub for it. |
| **layer**           | Composite operation with a body graph built from ops and other layers. Charts draw it as a collapsible sub-graph.                                                 |
| **model**           | A layer that is marked as a top-level entry point for tools.                                                                                                      |
| **tensor value**    | A runtime value flowing along a graph edge. Bound with `=`.                                                                                                       |
| **static value**    | A value known at definition time: hyper-parameters, shape symbols, loop indices, layer values. Bound with `let`.                                                  |
| **hyper-parameter** | A static argument of an op/layer (e.g. `out=64`, `kernel=3`).                                                                                                     |
| **parameter**       | A learnable tensor owned by an op/layer instance (`param`).                                                                                                       |
| **state**           | A non-learnable tensor owned by an instance (`state`), such as running statistics or fixed tables.                                                                |
| **instance**        | A concrete use of an op/layer with its own parameters.                                                                                                            |

**Elaboration** is the process by which tools resolve everything static:
imports, hyper-parameter values, static `if`, `for` unrolling, `assert`s, and
shape checking/inference. Shape symbols are static, but they may stay
*symbolic* (e.g. the batch size `N`) after elaboration (§7.4). A chart may show a *definition view* (one layer, symbolic
hyper-parameters, both static branches) or an *elaborated view* (a model with
concrete hyper-parameters and only the active branches).

---

## 3. Lexical structure

### 3.1 Comments and docstrings

- `#` starts a comment that runs to the end of the line.
- Docstrings are string literals in statement position. See §14.

### 3.2 Statements and lines

- One statement per line. There is no statement terminator.
- A statement continues on the next line when the line ends inside an open
  `(` or `[`, or ends with a binary operator or a comma. `=`, `->` and the
  type union `|` count as binary operators here. A comment at the end of the
  line does not change this.
- Inside a `{ ... }` block, newlines separate statements. A block's closing `}`
  ends the statement that opened it (this covers loop expressions such as
  `feats = for ... { ... }`).
- A definition header continues onto the next line when that line starts
  with `->`.
- Annotations (§13) may stand on their own line; they attach to the next
  item.

### 3.3 Identifiers

- `[A-Za-z_][A-Za-z0-9_]*`, plus Unicode letters (e.g. `α`, `σ`, `Wₒ`).
- Case-sensitive. Convention: op/layer/model names are `CamelCase`. Values,
  hyper-parameters and parameters are `snake_case`. Shape symbols are short
  upper-case names (`N`, `C`, `H`, `W`, `T`, `D`).
- `_` on its own is the discard target and the unknown-dimension marker.

### 3.4 Keywords

```
model layer op param state let import as
if else cond for in scan while yield group assert
true false nothing end
```

### 3.5 Literals

| Kind    | Examples                             |
|---------|--------------------------------------|
| integer | `0`, `42`, `1_000_000`               |
| float   | `0.5`, `1e-5`, `3.0`                 |
| bool    | `true`, `false`                      |
| string  | `"Stem"`, `"""multi-line"""`         |
| symbol  | `:same`, `:gelu`                     |
| nothing | `nothing` (absent optional argument) |
| tuple   | `(3, 3)`, `(64, 128, 256)`, `(1,)`   |
| shape   | `[N, 3, 224, 224]` (see §7)          |

**Strings.** `"..."` ends on its line. `"""..."""` may span lines; its line
breaks are `\n`, also in files with CRLF line breaks. Both forms accept these
escapes:

| Escape                             | Meaning                                                                   |
|------------------------------------|---------------------------------------------------------------------------|
| `\\` `\'` `\"`                     | backslash, single quote, double quote                                     |
| `\a` `\b` `\f` `\n` `\r` `\t` `\v` | bell, backspace, form feed, line feed, carriage return, tab, vertical tab |
| `\0`                               | NUL (octal escapes such as `\012` are not supported)                      |
| `\xHH`                             | code point U+00HH                                                         |
| `\uXXXX`, `\u{H...}`, `\UXXXXXXXX` | Unicode code point with 4, 1 to 6, or 8 hex digits                        |
| `\` before a line break            | nothing: the line break is skipped                                        |

Any other `\` sequence is an error.

**Numbers.** `_` separates digit groups and must stand between two digits
(`1_000_000`). An exponent needs at least one digit after `e`/`E` and its
optional sign (`1e-5`). Integer literals must fit into a signed 64-bit integer.

**Symbol vs. range.** A `:` directly followed by an identifier starts a symbol
only where an operand is expected (e.g. `mode=:bilinear`). After an operand, `:` is
the range operator (`0:L`). The rule is the same as Julia's. Keywords are not
identifiers, so `:end` is not a symbol.

**Numeric juxtaposition.** A numeric literal directly followed (without
whitespace) by an identifier or `(` means multiplication, as in Julia: `2C` is
`2 * C` and `4D` is `4 * D`. It binds tighter than `*` and looser than `^`.
Since an exponent needs a digit, `2e` and `2E` are juxtapositions, while `2e3`
is a float.

**Transpose.** `'` is the transpose operator (§8.1). It must directly follow an
operand, without whitespace (`k'`, `f(x)'`, `x''`). There are no character
literals.

**Floats and dots.** A float literal needs digits on both sides of the `.`
(`3.0`, not `3.`). So `2.*x` lexes as `2 .* x`.

---

## 4. Files, modules and imports

A file contains any number of `import` statements followed by any number of
`op`, `layer` and `model` definitions, in any order. Definitions in a file may
reference each other regardless of order.

```sinnd syntax
import std.nn                          # all public names of std.nn
import std.nn: Conv, BatchNorm       # selected names only
import std.nn as nn                    # qualified access only: nn.Conv
import "blocks.sinnd"                  # local file, relative to this file
import "vision/vit.sinnd": PatchEmbed
```

- An import has either `as <alias>` (qualified access only) or `: <names>`
  (selected names only), not both.
- **Modules.** The dotted module paths are the standard library modules
  `std.core` and `std.nn`; any other dotted path is an error. Every other
  file is imported with a string.
- **File paths** are relative to the importing file and separate directories
  with `/`; `.` and `..` are allowed. Absolute paths, `\`, `:` (drive
  letters) and empty components are errors. Two imports that name the same
  normalized path are the same file, which is loaded once.
- `std.core` (operators, math functions, tensor constructors, shape ops) is
  always imported implicitly.
- **Visibility.** Top-level definitions are public unless their name starts
  with `_` (`_Helper`). Private names are visible only in their own file.
- Imports are never re-exported. `import "blocks.sinnd"` makes the public
  definitions of `blocks.sinnd` visible, but not the names that file imports.
  Import cycles are allowed.
- Two top-level definitions of a file cannot have the same name.
- **Shadowing.** A local definition shadows an imported name. Tools should
  warn about this. Explicit imports shadow the names of the implicit
  `std.core` in the same way. If two explicit imports provide the same name
  (from different definitions), using that name unqualified is an error.
- An alias cannot be used for two different modules, and it cannot equal the
  name of a definition or of an unqualified import of the same file.
- A file may define several `model`s. Tools select one of the root file by
  name. Without a name, the root file must define exactly one `model`.

---

## 5. Definitions

### 5.1 Signatures

```
<kind> Name(<tensor inputs> ; <hyper-parameters>) -> <outputs> { <body> }
```

`<kind>` is `model`, `layer` or `op`. Tensor inputs come before `;` and
hyper-parameters after it. Both lists are optional, and the `;` may be omitted
when there are no hyper-parameters.

```sinnd
layer Dense(x: [B..., I]; out: int, use_bias: bool = true, act: layer = Identity)
    -> (y: [B..., out]) {
    param W: [I, out]
    y = x * W
    if use_bias {
        param b: [out]
        y = y .+ b
    }
    y = act(y)
}
```

**Tensor inputs**
- `name`, or `name: shape` with an optional shape (§7).
- `name = nothing` makes the input optional. Test it with `isnothing(name)`.
- `name...` is variadic: it takes any number of tensors as a tuple
  (e.g. `op Concat(xs...; axis: int)`). At most one variadic input is allowed,
  and it must come last.
- **Order:** required inputs first, then optional inputs, then at most one
  variadic input. Any other order is an error.
- A shape on a variadic input applies **to each element**, and its symbols
  unify across elements: in `xs...: [N, _, H, W]` all elements share `N`,
  `H` and `W`, while the `_` dim may differ. `len(xs)` is a static `int`.

**Hyper-parameters**
- `name: type`, `name: type = default`, or `name = default` (type inferred).
- A default may refer to earlier hyper-parameters and to shape symbols bound
  by the inputs (`hidden: int = 4D`).
- `= nothing` makes a hyper-parameter optional.
- An `int` hyper-parameter may appear in an input shape
  (`layer F(x: [N, dim]; dim: int)`). If the caller passes it, the input
  dimension is checked against it. If not, and it has no default, it is
  inferred from the input shape (§7.2).

**Outputs**
- A single output may be written bare (`-> y` / `-> y: [N, D]`) or
  parenthesized. Multiple outputs are parenthesized: `-> (h: [N, H], c: [N, H])`.
- Every output name must be bound in the body (layer/model). Its **last**
  binding is the output value. An input of the same name does not count: the
  body must rebind it (`h = ...`).
- An `op` may declare one **variadic output** `ys...`, as its last output and
  without a shape. Its body declares the number and the shapes of the
  elements as a static tuple of shapes (`ys: shapes`, §5.3). A call gives a
  static tuple of tensors, as `for ... yield` does (§12.5):
  `(q, k, v) = Split(x, (D, D, D), axis=-1)` or `parts = Split(...)`.

### 5.2 Hyper-parameter types

| Type                             | Values                                                                                                                                       |
|----------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------|
| `int`, `float`, `bool`, `string` | scalars                                                                                                                                      |
| `enum(:a, :b, ...)`              | one of the listed symbols                                                                                                                    |
| `(T1, T2, ...)`                  | fixed-length tuple, e.g. `(int, int)`; with one element `(int,)`                                                                             |
| `(T...)`                         | variable-length homogeneous tuple, e.g. `(int...)`                                                                                           |
| `shape`                          | a shape literal, e.g. `[N, T, H, D / H]`                                                                                                     |
| `array`                          | an `int`, `float` or `bool` scalar, or a rectangular nested tuple of them with one element type, e.g. `((1, 0), (0, 1))` (for `const`, §6.5) |
| `layer`                          | a layer value (§9.3)                                                                                                                         |
| `T1 \| T2`                       | union, e.g. `(int, int) \| enum(:same, :valid)`                                                                                              |

Parentheses around a single type only group it: `(int | float)` is `int | float`,
so a tuple with one element needs a comma: `(int,)`.

Static values are **strictly typed**. A value of the wrong type is an error.
Only two implicit conversions exist:

- **int-to-float**: an `int` is accepted where a `float` is expected
  (`eps: float = 1`).
- **Scalar-to-tuple promotion**: passing a scalar where a homogeneous fixed
  tuple is expected replicates it: `kernel=3` for `kernel: (int, int)`
  becomes `(3, 3)`. Where a variable-length tuple `(T...)` is expected, a
  scalar becomes a one-element tuple: `axes=-1` for `axes: (int...)` becomes
  `(-1,)`.

Within an `array`, `int` elements next to `float` elements convert to
`float`. A ragged nesting, or `bool` mixed with numbers, is an error.

Everything else, including float-to-int, symbol-to-string and tuples of the
wrong length, is an error.

### 5.3 `op` bodies

An `op` body describes only the interface. It may contain:

- a docstring,
- `param` / `state` declarations,
- `let` bindings, including `let x = for ... { yield ... }` (§12.5), and
  static `if` (e.g. for conditional parameters or derived dimensions),
- `assert` statements (§12.9),
- output shape declarations (`y: [N, out, Ho, Wo]`), and for a variadic
  output the tuple of its element shapes (`ys: shapes`).

Names bound by `let` in the body may also be used by annotations of the op
(e.g. `@onnx_attr`, see `doc/sinnd-interop.md`).

Output shape symbols that are not bound by inputs or hyper-parameters may be
defined by `let` in the body:

```sinnd
op Conv(x: [N, C, S...];
        out: int, kernel: (int...), stride: (int...) = 1, pad: (int...) = 0,
        dilation: (int...) = 1, groups: int = 1, use_bias: bool = true)
    -> (y: [N, out, R...]) {
    """Convolution over `[N, C, spatial...]` input with any number of spatial dims."""
    let r = len(S)
    let k = spread(kernel, r)
    let s = spread(stride, r)
    let d = spread(dilation, r)
    let p = spread(pad, 2 * r)
    let R = for i in 0:r {
        yield (S[i] + p[i] + p[i + r] - d[i] * (k[i] - 1) - 1) ÷ s[i] + 1
    }
    param weight: [out, C / groups, k...]
    if use_bias {
        param bias: [out]
    }
}
```

Ops with more involved shape rules compute them the same way, using static
expressions and the shape helpers from §6.4. Dimensions that depend on tensor
*values* (not shapes) are written `_`:

```sinnd
op Reshape(x: [S...]; shape: shape) -> (y: [R...]) {
    """Reshape to `shape`; at most one dim may be `_` and is inferred."""
    let R = fill(shape, prod(S) / prod(known(shape)))
}

op NonZero(x: [S...]) -> (idx: [_, len(S)])     # count depends on values
```

Rules that run over dims or inputs use a static `for` loop and the helpers
`broadcast`, `dims` and `remove` (§6.4):

```sinnd
op Permute(x: [S...]; perm: (int...)) -> (y: [R...]) {
    """Reorders the dims: dim `i` of the result is dim `perm[i]` of `x`."""
    let R = for p in perm {
        yield S[p]
    }
}

op Concat(xs...; axis: int) -> (y: [R...]) {
    """Joins tensors along `axis`; all other dims must agree."""
    let S = dims(xs[0])
    let a = ifelse(axis < 0, axis + len(S), axis)
    let sizes = for x in xs {
        yield size(x, a)
    }
    let head = S[0:a]
    let tail = S[a + 1:end]
    let R = [head..., sum(sizes), tail...]
}

op Split(x: [S...]; sizes: (int...), axis: int = 0) -> (ys...) {
    """Splits `x` along `axis` into parts of the given sizes."""
    let a = ifelse(axis < 0, axis + len(S), axis)
    assert sum(sizes) == S[a], "the sizes must add up to the split dim"
    let head = S[0:a]
    let tail = S[a + 1:end]
    let shapes = for n in sizes {
        yield [head..., n, tail...]
    }
    ys: shapes
}
```

Computations on symbolic dimensions produce symbolic results (§7.4). If a
computation depends on an unknown dimension (`_`), its result is unknown
(`_`) instead of an error.

An `op` with an empty interface body may omit the braces:

```sinnd
op ReLU(x: [S...]) -> (y: [S...])
```

### 5.4 `layer` and `model` bodies

These contain a sequence of statements (§12) that build the graph. `model` is
semantically identical to `layer`. It only marks an entry point. A model may be
used as a layer inside another model. For a model to be instantiated directly
by a tool, every hyper-parameter must have a default or be supplied by the tool.

**Recursion.** A layer may call itself directly or indirectly, as long as a
static condition ends the recursion (e.g. `if depth > 0 { ... UNetLevel(x,
depth=depth-1) ... }`). Elaboration must terminate. Tools may cap the
recursion depth and report non-termination as an error.

---

## 6. Values and expressions

### 6.1 Tensor vs. static values

| Bound with | Kind            | Examples                                             |
|------------|-----------------|------------------------------------------------------|
| `=`        | tensor value(s) | `h = ReLU(x)`, `(h, c) = LSTMCell(x, h, c)`          |
| `let`      | static value    | `let Dh = D / heads`, `let enc = Encoder(; dim=256)` |

Hyper-parameters, shape symbols and loop indices are static values. Static
values can be used anywhere a hyper-parameter or shape expression is expected.
Static scalars can also be used inside tensor expressions and as arguments of
tensor inputs as constants (`max(x, 0)`, `Where(m, x, 0.0)`).

`=` binds tensors only. A static value is bound with `let`, and a constant
tensor is made with `const(...)` (§6.5): `y = 0.5` and `y = ReLU` are errors.

**One namespace.** Static and tensor names share a single namespace per
definition. `let` names are immutable: they cannot be rebound, except that a
`for` pattern variable takes a new value in each iteration. A tensor binding
must not reuse a static name, and vice versa.

### 6.2 Rebinding

A name may be bound repeatedly. Each `=` creates a new graph value, and later
uses refer to the latest binding:

```sinnd fragment
x = Conv(img, out=64, kernel=3, pad=1)
x = BatchNorm(x)
x = ReLU(x)
```

Rebinding also drives loop-carried state (§12.4) and branch merging (§12.2).
Tools give rebound values stable ids by suffixing: `x`, `x#2`, `x#3`.

### 6.3 Shape-annotated bindings

Any single-target assignment may assert a shape:

```sinnd fragment
h: [N, T, D] = Linear(x, out=D)
```

The statement `name: shape` asserts the shape of the tensor `name`, which must
be bound before. In an `op` body it declares the shape of the output `name`
(§5.3).

### 6.4 Static expressions

Static expressions support integer/float arithmetic (`+ - * / ÷ % ^`),
comparisons, `&& || !`, tuple indexing, and these functions:

`min`, `max`, `abs`, `sqrt` (= `√`), `exp`, `log`, `sin`, `cos`, `tanh`,
`sigmoid`, `atan`, `atan2(y, x)`, `sign` (-1, 0 or 1, of the type of its argument), `floor`,
`ceil` and `round` (float rounded down, up or to the nearest `int`, halves to the even one; an
error if it does not fit, `_` if the float is symbolic or unknown), `div` (= `÷`, floor), `cdiv`
(ceiling division), `len` (tuple length), `size(x, axis)` (dimension of a tensor, possibly
symbolic, `_` if unknown), `isnothing`, `ifelse(cond, a, b)`, `zip`, `enumerate`.

**Dispatch by argument kind.** The lower-case math functions (`abs sqrt exp
log sin cos tanh sigmoid atan atan2 floor ceil round sign min max`) also exist as tensor ops in
`std.core`.
Applied to static scalars, they compute a static result. Applied to tensors,
they create an op node. CamelCase reductions (`Sum`, `Max`, ...) are
tensor-only. `sum` and `prod` on tuples or shapes are static-only.

Shape and tuple helpers: `prod(t)` and `sum(t)` (product/sum of all
elements), `known(s)` (the shape `s` without its `_` dims), `fill(s, v)`
(`s` with its single `_` replaced by `v`, or `s` itself if it has no `_`),
`broadcast(s, t, ...)` (the broadcast of shapes, see below), `dims(x)` (the
shape of a tensor `x` with its symbolic and `_` dims, or of an `array` value),
`remove(s, axes)` (`s` without the dims at the indices `axes`, an `int` or
a tuple; negative indices count from the end) and `spread(t, n)` (the tuple `t`
brought to length `n`: a scalar or a tuple of one value is repeated `n` times,
a tuple of `n / 2` values twice, a tuple of `n` values is kept; any other
length is an error). `spread` gives the per-dim hyper-parameters of ops with
any number of spatial dims: `kernel=3` of a 2-D `Conv` is
`spread((3,), 2) == (3, 3)`, and `spread(pad, 4)` turns one padding, one per
dim or the begins followed by the ends into the four ONNX `pads`. Shape values can be indexed
(`S[0]`), sliced (`S[1:end]`) and splatted into shape literals (`[S..., D]`).
A static tuple of dims, such as the result of a `for` loop that yields dims,
can be splatted the same way.

`broadcast` follows NumPy: the shapes are aligned at their last dim, a
missing dim or a dim `1` takes the other dim, and equal dims stay. Two
different concrete dims (neither `1`) are an error. A symbolic dim against
`1` gives the symbolic dim. Two symbolic dims that cannot be proven equal, or
any dim against `_`, give `_` (accepted as in §7.3).

`inf` is the predefined static float infinity (`-inf` is minus infinity).
Static float arithmetic follows IEEE 754.

The functions above that are no `std.core` ops, and `inf`, are builtins, and
so is the op `Rearrange` (§7.5). They rank like the names of `std.core` (§4):
local values, definitions and explicit imports shadow them, and tools warn
about a definition or import that does.

In static integer expressions, `/` must divide exactly (otherwise it is an
error). Use `÷` for floor division. `%` is the floored remainder with the sign
of the divisor (`-7 % 3 == 2`), so `a == (a ÷ b) * b + a % b`; the same holds
for floats. An integer `^` needs an exponent `>= 0`; use a float base for a
negative exponent (`2.0^-i`). Integer overflow (beyond 64 bits) and division
by zero are errors. `zip` needs arguments of equal length.

### 6.5 Tensor constants

`[...]` is the shape literal, so constant tensors are built with
`const(...)` from `std.core`, using nested static tuples. The shape is
inferred:

```sinnd fragment
let sobel = ((1, 0, -1), (2, 0, -2), (1, 0, -1))
k = const(sobel)                        # k: [3, 3]
```

`arange` gives the integers below its argument, or floats if any argument is
a float: float positions are `arange(T, step=1.0)`.

Larger tables (e.g. lookup tables, fixed positional encodings) should be a
`state` with an `@init` hint or a docstring.

Random tensors come from `random_uniform` and `random_normal` (shape given)
or `random_uniform_like` and `random_normal_like` (shape of a tensor). They
are run-time values: every run draws new values, unless a `seed` is given,
which is passed on to the runtime. Tools never evaluate them, so their output
stays deterministic (e.g. random masking in MAE):

```sinnd fragment
noise = random_uniform_like(zeros([N, 196]))
(_, order) = TopK(noise, k=49, largest=false)     # order: [N, 49], 49 random tokens
```

---

## 7. Shapes

Shapes are optional everywhere. When present, they are **contracts**: tools
check them and use them to infer undeclared shapes.

### 7.1 Syntax

```sinnd partial
[N, 3, 224, 224]      # symbols and literals
[N, 2C, H / 2, W / 2] # static expressions
[N, _, D]             # `_`: unknown dimension
[..., D]              # `...`: any number of leading dims (anonymous)
[B..., D]             # `B...`: named variadic dims, can be reused
[]                    # scalar
```

- A signature input shape binds its symbols (§7.2) and has at most one `...`
  or `X...`.
- Every other shape (outputs, shape declarations, `param`, shape values in
  expressions) has at most one `...`, and its `X...` splat bound shape or
  tuple values, any number of them: `[head..., n, tail...]`.
- A `shape`-typed hyper-parameter can be splatted into a shape: `[s...]`.

### 7.2 Binding and unification

- Within one definition, a shape symbol is bound at its first occurrence in the
  input shapes (left to right) or by a `let`. Every later occurrence must agree.
  Only a whole dim (`C`, `B...`) binds a symbol. The names of a dim expression
  (`2C`, `H / 2`) must be bound before.
- A name that is an `int` hyper-parameter is not a new symbol in a shape. It
  refers to the hyper-parameter: if supplied, the dimension is checked, and
  otherwise the hyper-parameter is inferred from the dimension (§5.1).
- Bound shape symbols are static `int` values in the body (`hidden=4D`).
  Named variadic dims (`B...`) are static `shape` values.
- Shape symbols are local to a definition. `N` in a caller and `N` in a callee
  are unrelated, and they unify through the call.

### 7.3 Checking rules

- When both sides are concrete, a mismatch is an error.
- A symbolic equality that the checker cannot decide (e.g. `H / 2` against
  `(H - 1) ÷ 2 + 1`) is accepted. Tools may warn about it. The operator guard
  rails are the exception for two different shape symbols (§8.1).
- Undeclared shapes are inferred from op/layer signatures where possible and
  otherwise remain unknown. Charts show whatever is known.

### 7.4 Symbolic dimensions

After elaboration, a shape symbol is either **concrete** (an integer) or
**symbolic**. Batch and sequence sizes are typically symbolic.

- Symbolic dims may be used wherever tensor ops need dimension values
  (`zeros([N, H])`, `Reshape(x, [N, T, heads, Dh])`, slicing `pos[0:T, :]`).
  Implementations obtain them at runtime from the shape of the tensor that
  bound them (like ONNX `Shape`). Charts show them symbolically.
- Static floats computed from symbolic dims (`2.0 / (W - 1)`, `1 / √T`)
  stay symbolic too: they are known at run time and may be scalar operands
  of tensor ops (`x * (2.0 / (W - 1))`), which implementations compute at
  run time from the dims. Comparisons of them cannot be decided, and the
  contexts below that need concrete values reject them like symbolic dims.
- Static control and checks need **concrete** values: a static `if`
  condition, `for` ranges, `assert` conditions (§12.9), and shapes of
  `param`/`state`. If one of these depends on
  a symbolic dim, it is an elaboration error. `assert` is the exception: it is
  accepted with a warning.
- `_` remains distinct: it marks a dimension that is not known even
  symbolically (e.g. data-dependent sizes).
- After elaboration, every `_` dim of a tensor that an op produces (and of a
  shape declaration, and one that `size(x, axis)` reads from a tensor of
  unknown rank) is a **run-time dim** of that tensor: equal only to itself,
  it can be used as a value like a symbolic dim (`let M = size(idx, 0)`,
  `arange(M)`, `zeros([M, C])`, `(M + K - 1) ÷ K`), and implementations
  obtain it at run time from the shape of that tensor. Run-time dims and
  values computed from them are still shown as `_`, and the contexts below
  that need concrete values reject them like symbolic dims.
- Shape symbols and run-time dims are never negative, so comparisons such as
  `max(M, 1) >= 1` can be decided and `max(T, 0)` is `T`. Symbolic
  hyper-parameters of the definition view may be negative.
- In the definition view (§2), a dim written as an expression whose value is
  not known there (e.g. an element of a variable-length tuple
  hyper-parameter) is an opaque symbol named by the expression, not `_`. So
  `Reshape(x, [N, size[0], size[1]])` checks, while `Reshape(x, [_, _])`
  stays an error.

### 7.5 Rearranging axes

`Rearrange(x, from, to)` reorders, splits and merges the axes of a tensor. Its
two patterns are shape literals that name the axes: `from` describes `x`, `to`
the result.

```sinnd
import std.nn

layer WindowAttention(x: [N, H, W, C]; heads: int, window: int) -> (y: [N, H, W, C]) {
    """Self-attention inside each `window` x `window` window of the map."""
    let M1 = window
    let M2 = window
    t = Rearrange(x, [N, (Gh, M1), (Gw, M2), C], [(N, Gh, Gw), (M1, M2), C])
    t = MultiHeadAttention(t, heads=heads)                 # [N Gh Gw, window^2, C]
    y = Rearrange(t, [(N, Gh, Gw), (M1, M2), C], [N, (Gh, M1), (Gw, M2), C])
}
```

A pattern dim is one of:

| Dim           | Meaning                                                                     |
|---------------|-----------------------------------------------------------------------------|
| `a`           | an axis named `a`                                                           |
| `(a, b, ...)` | one dim made of the axes, the first one outermost (row-major); `(a)` is `a` |
| `1`, `()`     | a dim of size 1 without an axis                                             |
| `B...`        | any number of dims, kept together in their order; at most one per pattern   |

- Every name appears at most once in a pattern: `[N, M, M]` is an error. Axes
  that must have the same size get names of their own and an `assert`.
- `to` names exactly the axes and the splat of `from`. Only dims of size 1
  (`1`, `()`) may be added or dropped.
- A name of `from` that is bound already (a shape symbol, hyper-parameter or
  `let` value of the definition) names the axis and checks its size (§7.3).
  A name that is not bound yet is **bound by the call**, as a shape symbol of
  the definition (§7.2): `Gh` above is `H / window`. A splat binds a `shape`
  value. The names are visible after the call like the names of a `let` at its
  place, so the second `Rearrange` above checks the sizes against the first.
- A group of `from` may have at most one axis of unknown size; it is solved by
  exact division (§6.4). With `[N, (Gh, M1), ...]`, `M1` must be bound before.
- The rank of `x` must equal the number of dims of `from`, or exceed it with a
  splat.

`Rearrange` is one op node (§15.1), named like an op call. The patterns are
static arguments; with sizes, they are its hyper-parameters in charts.
Exporters write it as a reshape to the axes of `from`, a transpose to their
order in `to` and a reshape to the dims of `to`, leaving out the steps that
change nothing.

---

## 8. Operators

SiNND uses Julia's operator conventions with **guard rails** that catch common
mistakes by users coming from NumPy or PyTorch.

### 8.1 Arithmetic on tensors

| Expression         | Meaning                                                                            | Rules                                                                                                                                                                                                                                                                                                                   |
|--------------------|------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `a * b`            | **matrix multiplication** (`MatMul`), or scaling if either side is a static scalar | Contracts the last dim of `a` with the second-to-last dim of `b` (or with its only dim if `b` is rank 1). A rank-1 `a` has no row dim, as in NumPy. Leading batch dims broadcast. Any other tensor·tensor use is an error: *"shapes [N,D] * [N,D] are not matmul-compatible; use `.*` for elementwise multiplication"*. |
| `a .* b` / `a ⊙ b` | elementwise multiply (`Mul`)                                                       | broadcasting                                                                                                                                                                                                                                                                                                            |
| `a + b`, `a - b`   | elementwise add/sub                                                                | shapes must be equal, or one side is a static scalar                                                                                                                                                                                                                                                                    |
| `a .+ b`, `a .- b` | elementwise add/sub                                                                | broadcasting                                                                                                                                                                                                                                                                                                            |
| `a / s`            | divide by a static scalar                                                          | `s` must be a static scalar. Tensor/tensor is an error that suggests `./`                                                                                                                                                                                                                                               |
| `a ./ b`           | elementwise divide (`Div`)                                                         | broadcasting                                                                                                                                                                                                                                                                                                            |
| `a .^ b`           | elementwise power (`Pow`)                                                          | broadcasting. `^` is for scalars only, so there is no matrix power                                                                                                                                                                                                                                                      |
| `-a`               | negation (`Neg`)                                                                   |                                                                                                                                                                                                                                                                                                                         |
| `a'`               | transpose of the last two dims (`Transpose`)                                       | rank ≥ 2                                                                                                                                                                                                                                                                                                                |
| `√a`               | `sqrt(a)`                                                                          | elementwise                                                                                                                                                                                                                                                                                                             |

**Symbols in the guard rails.** For `*` of two tensors and the undotted `+`
and `-`, two different shape symbols (whole dims of the input shapes, §7.2)
count as different dims, although they could be equal at run time: `[N, D] *
[N, D]` and `[N, D] + [M, D]` are errors. Hyper-parameters and dim expressions
keep the rule of §7.3; bind dims that must be equal to one symbol.

Broadcasting follows NumPy rules (align trailing dims; size 1 or missing dims
stretch), but it only happens with **dotted** operators. A dotted operator
needs at least one tensor operand. With two static operands it is an error;
use the undotted operator (`2 * 3`, `n == 2`).

**Scalar means static.** In this table, "scalar" always means a *static*
value (literal, hyper-parameter, shape symbol, `let` value). A rank-0 tensor
is still a tensor, so `tensor * tensor` is always `MatMul`, and a rank-0
tensor must be combined with the dotted operators (`.*`, `.+`, `./`). This
way, the op node is determined without knowing any shapes.

Julia's dot-call syntax (`sigmoid.(x)`) is **not** supported. Elementwise ops
such as `sigmoid`, `tanh` or `ReLU` are elementwise by declaration, so the plain
call `sigmoid(x)` is the only spelling. Dots are reserved for broadcasting
operators.

### 8.2 Comparison and logic

| Static values               | Tensors (elementwise, broadcasting)  |
|-----------------------------|--------------------------------------|
| `== != < <= > >=` (`≠ ≤ ≥`) | `.== .!= .< .<= .> .>=` (`.≠ .≤ .≥`) |
| `&& \|\| !`                 | `.& .\| !`                           |

Unary `!` on a tensor is elementwise. Comparisons do not chain.

### 8.3 Precedence (highest first)

| Level | Operators                                                                        | Assoc. |
|-------|----------------------------------------------------------------------------------|--------|
|     1 | postfix: call `f(...)`, index `x[...]`, member `a.b`, transpose `'`, splat `...` | left   |
|     2 | `^` `.^`                                                                         | right  |
|     3 | numeric juxtaposition `2C`                                                       | —      |
|     4 | prefix `-` `+` `!` `√`                                                           | —      |
|     5 | `*` `/` `.*` `./` `⊙` `÷` `%`                                                    | left   |
|     6 | `+` `-` `.+` `.-`                                                                | left   |
|     7 | range `:`                                                                        | —      |
|     8 | comparisons                                                                      | none   |
|     9 | `&&` `.&`                                                                        | left   |
|    10 | `\|\|` `.\|`                                                                     | left   |

So `-x^2` is `-(x^2)`, `0:L-1` is `0:(L-1)`, and `q * k' / √d` is
`(q * (k')) / (√d)`.

The exponent of `^` and `.^` may start with a prefix operator: `2^-i` is
`2^(-i)`. A numeric juxtaposition in an exponent belongs to the exponent, as in
Julia: `2^3C` is `2^(3C)`, while `2C^2` is `2 * (C^2)`.

### 8.4 Unicode

Unicode is allowed in identifiers and for these operators. Each has an ASCII
equivalent. Both forms are equally valid, and formatters preserve whatever the
author wrote.

| Unicode    | ASCII         |
|------------|---------------|
| `√x`       | `sqrt(x)`     |
| `a ⊙ b`    | `a .* b`      |
| `a ÷ b`    | `div(a, b)`   |
| `≠ ≤ ≥`    | `!= <= >=`    |
| `.≠ .≤ .≥` | `.!= .<= .>=` |

### 8.5 Graph mapping

Every operator application is an op node of the corresponding `std.core` op
(`MatMul`, `Mul`, `Add`, `Sub`, `Div`, `Pow`, `Neg`, `Transpose`, `sqrt`,
`Equal`, `Less`, `Not`, `And`, `Or`, ...). Charts display the operator
symbol as the node label. Scalars in tensor expressions become constant inputs.

---

## 9. Calls, instances and weight sharing

### 9.1 Call syntax

```sinnd fragment
y = Conv(x, out=64, kernel=3)            # tensor args, then name=value
y = Conv(x; out=64, kernel=3)            # ';' after tensor args is optional
y = Reshape(x, [N, T, heads, Dh])        # positional hyper-parameter
y = Concat(a, b, c, axis=1)              # variadic input
y = Concat(feats..., axis=1)             # splat a tuple of tensors
y = Attention(x, mask=m, heads=8)        # tensor inputs may be passed by name
y = Conv(x; out, kernel=3)               # after ';': `out` is `out=out`
h = zeros([N, H])                        # op without tensor inputs: applied
```

- Positional arguments come before named arguments. They bind first to the
  tensor inputs in order, then to the hyper-parameters in declaration order. A variadic input takes all remaining
  positional tensor arguments, so hyper-parameters after it must be named.
  Optional tensor inputs are best passed by name.
- Named arguments bind to tensor inputs or hyper-parameters by name. After
  the `;`, a bare name `n` is short for `n=n`, so a value is passed on under
  its own name: `Block(x; heads, window, shift=0)`. A keyword directly
  followed by `=` is an argument name as well. It can only
  match in annotations, e.g. the ONNX attribute in `@onnx_attr(group=groups)`,
  since inputs and hyper-parameters cannot be named like keywords.
- A call whose argument list **starts with `;`** produces a layer value
  (§9.2). Every other call applies the op/layer, including `Name()` and
  `Name(out=3)`.
- Multiple outputs are destructured: `(h, c) = LSTMCell(x, h, c)`. Use `_` to
  discard one: `(_, c) = ...`. An op with a variadic output (§5.1) gives a
  static tuple of tensors, which is destructured the same way or bound to one
  name.
- A single named output can be selected with `.`: `h = LSTMCell(x, h, c).h`.
- Assigning a multi-output call to a single target (`h = LSTMCell(x, h, c)`)
  is an error. The error message suggests destructuring, `_` or `.h`. The same
  holds for using a multi-output call directly as an operand.

### 9.2 Fresh instances vs. shared instances

- **A direct call creates a fresh instance** with its own parameters:
  `Conv(x, out=64, kernel=3)`.
- **`let` binds a named instance.** Every call through that name shares the
  same parameters:

```sinnd fragment
let enc = Encoder(; dim=256)   # instance: hyper-params set, no inputs yet
a = enc(x1)
b = enc(x2)                    # same weights as `a`
c = Encoder(x3, dim=256)       # separate weights
```

- `Name(; hyper-params)` (with a leading `;`) produces a layer value. The bare
  name `ReLU` is the layer value with default hyper-parameters. `Name()` and
  `Name(hp=...)` *apply* a layer that has no (required) tensor inputs.
- **Shape binding of shared instances.** Hyper-parameter defaults and
  parameter shapes that depend on input shape symbols are resolved at the
  **first application** of the instance. Every later application must unify
  with the hyper-parameters and with the symbols that the shapes of its
  `param`s and `state`s (directly or through `let`s) and its static `if`
  conditions depend on, as bound then; its other shape symbols bind anew, so
  one convolutional head can serve feature maps of different sizes. A
  concrete mismatch is an error, and an undecidable one is accepted with a
  warning (§7.3). One instance always has one set of parameter shapes: a
  later application that would give a parameter of a call in its body
  another shape is an error when elaborating.
- Parameters and state of a `let`-bound instance can be accessed by member
  syntax, which enables weight tying. A member path may pass through nested
  `let`-bound instances inside layer bodies, and through elements of
  `let`-bound instance tuples (`blocks[3]`, §12.5). Every step except the last
  must name a `let`-bound instance, and the last step must name a `param` or
  `state`. Instances created by direct calls have no name and cannot be
  reached.

```sinnd fragment
let embed = Embedding(; num=vocab, dim=D)
x = embed(tokens)
logits = x * embed.weight'

let enc = Encoder(; dim=256)          # Encoder's body contains: let embed = Embedding(...)
logits = h * enc.embed.weight'        # path through nested let-names
```

Charts may draw all calls of a shared instance as one box, or mark them with a
shared-instance badge.

### 9.3 Higher-order layers

Hyper-parameters of type `layer` accept layer values:

```sinnd partial
layer MLP(x: [B..., D]; hidden: int = 4D, act: layer = GELU) -> (y: [B..., D]) {
    y = Linear(act(Linear(x, out=hidden)), out=D)
}

h = MLP(x, act=SiLU)
h = MLP(x, act=LeakyReLU(; slope=0.1))
```

Instance semantics of passed layers:

- A layer value written inline (`act=SiLU`, `act=LeakyReLU(; slope=0.1)`) is a
  **template**: each call site inside the receiving layer creates a fresh
  instance.
- A `let`-bound instance that is passed along (`act=my_act`) stays **shared**.
- A `layer`-typed hyper-parameter that is passed on (`act=act`) keeps its
  nature: a template stays a template, and a shared instance stays shared.
- A layer value is fully configured. Calling it (`act(y)`) takes **tensor
  arguments only**. Adding or overriding hyper-parameters at that call site
  (`act(y, slope=0.2)`) is an error. Configure the value where it is created
  instead (`act=LeakyReLU(; slope=0.2)`).

---

## 10. Parameters and state

```sinnd fragment
param W: [I, out]               # learnable
"""Projection matrix."""        # optional docstring for the line above (§14)
state running_mean: [C]         # non-learnable (running statistics, fixed tables)
```

`state` follows the same rules as `param` below. It only differs in that it
is not learned.

- Declared inside `op`, `layer` or `model` bodies, optionally inside static
  `if` blocks and groups, but not inside loops or `cond` branches.
- A parameter name is a tensor value in the enclosing body (`y = x * W`).
- The shape is optional (`param W`) but strongly recommended, since skeleton
  exporters use it.
- Parameters are owned by the instance. They are not visible at call sites
  except through member access on a `let`-bound instance (§9.2).

---

## 11. Indexing and slicing

Indices are **0-based**. Ranges are **half-open**, and negative indices count
from the end.

```sinnd partial
x[0]              # first element along axis 0 (removes the axis)
x[:, 0, :]        # first token: [N, T, D] -> [N, D]
x[:, 1:end, :]    # drop first token; `end` = size of that axis
x[:, 0:T-1]       # all but last
x[..., -1]        # last element of the last axis
x[:, 0:2:end]     # every second element (start:step:stop)
```

- `:` alone selects a whole axis, and `...` stands for remaining axes.
  Missing trailing indices count as `:` (so `x[0]` on `[N, T, D]` gives
  `[T, D]`).
- Index expressions must be static (symbolic dims such as `T` are allowed,
  §7.4). Use `Gather` / `Slice` ops for value-dependent indexing.
- Ranges are also used by `for`: `0:L` yields `0, 1, ..., L-1`.
- Static tuples are indexed the same way: `kernel[0]`. Their indices and slice
  bounds must lie within the tuple or shape (bounds from `-len` to `len`), so
  `S[0:5]` on a rank-3 shape is an error, while `S[3:end]` is empty.
- The same holds for a tensor axis of concrete size: on `x: [N, 4]`, `x[:, 4]`
  and `x[:, 0:5]` are errors. Symbolic sizes are not checked.

---

## 12. Statements and control flow

### 12.1 Statement overview

| Statement                     | Form                                           |
|-------------------------------|------------------------------------------------|
| assignment                    | `x = expr`, `(a, b) = expr`, `x: shape = expr` |
| static binding                | `let name = static_expr`                       |
| parameter / state             | `param name: shape`, `state name: shape`       |
| shape assertion / declaration | `name: shape`                                  |
| static branch                 | `if c { ... } else if c2 { ... } else { ... }` |
| dynamic branch                | `cond t { ... } else { ... }`                  |
| static loop                   | `for i in range { ... }`                       |
| sequence loop                 | `scan v in t, axis=k { ... }`                  |
| dynamic loop                  | `while t, max=n { ... }`                       |
| loop output                   | `yield expr`, `yield (a, b)`                   |
| static assertion              | `assert cond`, `assert cond, "message"`        |
| visual group                  | `group "Title" { ... }`                        |
| docstring                     | `"""..."""`                                    |

### 12.2 `if`: static branch

The condition is a static `bool`. During elaboration only the active branch
exists. Definition-view charts may show all branches with their conditions.

```sinnd fragment
if pre_norm {
    y = x + Attn(LayerNorm(x))
} else {
    y = LayerNorm(x + Attn(x))
}
```

### 12.3 `cond`: dynamic branch

The condition is a scalar **tensor**, evaluated at runtime (like ONNX `If`).
Charts draw both branches.

```sinnd fragment
cond Any(mask) {
    y = MaskedAttention(x, mask)
} else {
    y = Attention(x)
}
```

**Scoping for `if` and `cond`:**
- A name bound in a branch is visible after the statement if it is bound in
  **every** branch, or if it was already bound before the statement. In the
  second case a branch that does not rebind it passes the old value through.
- Names bound in only some branches, and not before, are local to the branch.
- `else` is optional.
- **Shapes after `cond`.** If the branches give a visible name different
  shapes, they are merged dim by dim: equal dims are kept and differing dims
  become `_` (e.g. `[N, T, D]` and `[N, 1, D]` give `[N, _, D]`). Different
  ranks are an error. (After a static `if`, only the active branch exists, so
  no merging is needed in the elaborated view.)

### 12.4 Loops: common rules

- **Carried state is implicit.** A name bound *before* the loop and rebound
  *inside* the body is carried to the next iteration, and its final value is
  visible after the loop.
- Names first bound inside the body are local to one iteration.
- **`yield`** emits per-iteration outputs and may appear at most once, at the
  top level of the body (a `group` there does not count as nesting). The loop
  expression's result is the collected outputs. With `yield (a, b)` the loop
  has two results: `(as, bs) = scan ...`.
- A loop with `yield` must be bound (`ys = for ...`, `let R = for ...`), and a
  bound loop must have a `yield`.

| Loop    | Iterations                 | Body instances                                                                | `yield` collects into                                           |
|---------|----------------------------|-------------------------------------------------------------------------------|-----------------------------------------------------------------|
| `for`   | static count               | **fresh per iteration** (each iteration is its own copy, like stacked blocks) | static tuple of tensors, of layer instances or of static values |
| `scan`  | length of the scanned axis | **one shared body** for all iterations                                        | tensor stacked along the scan axis                              |
| `while` | dynamic, bounded by `max`  | **one shared body** for all iterations                                        | tensor stacked along `axis` (default 0)                         |

To share weights across `for` iterations, bind the instance with `let` before
the loop.

### 12.5 `for`: static repetition

```sinnd fragment
for i in 0:depth {
    x = Block(x, heads=heads, dilation=2^i)   # i is a static int
}

for (width, stride) in zip((64, 128, 256, 512), (1, 2, 2, 2)) {
    x = ResBlock(x, out=width, stride=stride)
}

feats = for s in 0:4 {          # feats: tuple of 4 tensors
    x = Stage(x, level=s)
    yield x
}
y = Concat(feats..., axis=1)
```

- Iterates over a static range or a tuple (of static values, tensors or layer
  instances). Destructuring is allowed.
- **Static tuples.** A `let`-bound `for` that yields static values produces a
  static tuple of them: `let R = for p in perm { yield S[p] }`. Op bodies
  compute shapes dim by dim this way (§5.3).
- **Instance tuples.** A `let`-bound `for` that yields layer values produces a
  static tuple of shared instances, one per element:

```sinnd fragment
let blocks = for i in 0:depth {
    yield Block(; heads=heads)
}
for i in 0:depth {
    x = blocks[i](x)
}
w = blocks[3].attn.weight            # member path through a tuple element
```
- Charts draw a `for` as a frame labelled `× n` by default. Elaborated views
  may unroll it (see `@unroll`, §13).

### 12.6 `scan`: iteration over a sequence axis

```sinnd fragment
h = zeros([N, H])
ys = scan xt in x, axis=1 {        # xt: x with axis 1 removed -> [N, I]
    h = cell(xt, h)                # h is carried
    yield h                        # ys: [N, T, H]
}
```

- Options: `axis` (default `0`), `reverse` (default `false`). With
  `reverse=true` the iterations run from the last element to the first, but
  yielded values are stacked at their **original positions**, so `ys[t]`
  belongs to `x[t]`.
- Several sequences of equal length: `scan (a, b) in (x, y), axis=1 { ... }`.
- Charts draw a frame around the body, with the carried values as back-edges.

### 12.7 `while`: data-dependent loop

```sinnd fragment
tok = bos
done = full([N], false)
tokens = while !All(done), max=max_len, axis=1 {
    tok = ArgMax(decoder(tok, memory), axis=-1)
    done = done .| (tok .== eos)
    yield tok                      # tokens: [N, _]
}
```

- The condition is a scalar tensor, evaluated **before** each iteration. At
  least one value it depends on must be carried, i.e. rebound in the body.
  (Tensors carry no element type, so whether it is boolean is not checked.)
- Options: `max` (static upper bound, optional but recommended), `axis` for
  stacking yielded values (default `0`).
- The stacked dimension of `while` results is `_` (unknown).

### 12.8 `group`: visual grouping

```sinnd fragment
group "Stem" {
    x = Conv(img, out=64, kernel=7, stride=2, pad=3)
    x = MaxPool(x, kernel=3, stride=2, pad=1)
}
```

A `group` has **no** semantic effect and introduces no scope: names flow in
and out freely. It only produces a cluster in charts. Use it for structure that
does not deserve its own reusable layer.

### 12.9 `assert`: static assertions

```sinnd fragment
assert D % heads == 0, "heads must divide D"
assert T <= context
```

- The condition is a static `bool` and is checked during elaboration. A false
  condition is an error that reports the message.
- If the condition depends on a symbolic dimension and cannot be decided, it
  is accepted with a warning. Skeleton exporters may emit it as a runtime
  check.
- Allowed in `op`, `layer` and `model` bodies, including inside static `if`
  and `for`.

---

## 13. Annotations

Annotations attach tool metadata to definitions, statements, `param`/`state`
declarations, groups and signature inputs. They are written before the item,
on the same line or the line above (inside a signature: directly before the
input):

```sinnd partial
@collapsed
layer MLP(x; hidden: int) -> (y) { ... }

@label("Query projection") q = Linear(x, out=D)

@unroll
for i in 0:3 { x = Block(x) }

@init(:kaiming_normal) param W: [I, out]

model LM(@dtype(:int64) tokens: [N, T]) -> (logits) { ... }
```

- Syntax: `@name` or `@name(args)` with the same argument syntax as calls.
  The `(` must directly follow the name, so `@hidden (a, b) = f(x)` is the
  annotation `@hidden` on a destructuring assignment.
- Annotations never change semantics. Tools ignore annotations they do not
  know.
- **Target.** An annotation on a statement that creates a single node applies
  to that node. If the statement creates several nodes (e.g.
  `@label("downsample") skip = BatchNorm(Conv(x, ...))`), they form an
  anonymous cluster, like a `group`, and the annotation applies to that
  cluster. `@hidden` hides all nodes of the statement.

Standard annotations:

| Annotation                                   | Applies to                         | Meaning                                                                                                                                                                                                                          |
|----------------------------------------------|------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `@label(s)`                                  | any                                | display name in charts                                                                                                                                                                                                           |
| `@note(s)`                                   | any                                | short note shown next to the node                                                                                                                                                                                                |
| `@color(s)`                                  | any                                | chart color hint (CSS color string)                                                                                                                                                                                              |
| `@collapsed` / `@expanded`                   | layer, group, loop                 | default chart state                                                                                                                                                                                                              |
| `@unroll`                                    | `for`                              | draw iterations individually in elaborated charts                                                                                                                                                                                |
| `@repeat(n)`                                 | op, layer                          | the definition computes `n` parallel copies of the same function (e.g. attention heads). `n` is a static expression over the hyper-parameters and shape symbols, evaluated per call; charts label the call `× n` unless `n` is 1 |
| `@dims(n)`                                   | op, layer                          | the number of dims the call works on, for definitions generic over it (`@dims(len(S))` on `Conv`); evaluated like the `n` of `@repeat`. Charts append `<n>d` to the label of the call (`Conv2d`), or `?d` where `n` is not known |
| `@hidden`                                    | statement, param                   | omit from charts (e.g. reshape plumbing)                                                                                                                                                                                         |
| `@init(...)`                                 | param, state                       | initialization hint, not standardized                                                                                                                                                                                            |
| `@dtype(s)`                                  | model input, layer input           | element type hint for exporters (e.g. `:int64`). Not checked, and tool settings override it. See `doc/sinnd-interop.md` §2.3                                                                                                     |
| `@onnx_name(s)` / `@onnx_name(param=s, ...)` | model input, param, state, op call | the ONNX name of a model input, `param` or `state`, or of the params of an op call (named arguments). Written by importers, used by exporters instead of the member path. See `doc/sinnd-interop.md` §3.5                        |
| `@rewrite`                                   | layer                              | marks a rewrite rule: tools given its file show every subgraph that computes the same as the layer body as a call of the layer (§15.3)                                                                                           |

---

## 14. Documentation

Documentation follows Python conventions:

- `#` comments are for readers of the source and are **not** exported.
- A string literal as the **first statement** of a body is the docstring of
  that `op` / `layer` / `model`.
- A string literal **directly after** a `param`, `state`, `let` or
  assignment line documents that item (PEP 257 attribute-docstring style).
- A string literal anywhere else in statement position has no effect. Tools
  warn about it ("string literal has no effect") and treat it as a comment.

```sinnd syntax
layer Attention(x: [N, T, D]; heads: int, causal: bool = false) -> (y: [N, T, D]) {
    """
    Multi-head scaled dot-product self-attention.

    Args:
        heads: number of attention heads; must divide D.
        causal: mask out future positions.
    """
    let Dh = D / heads
    "Per-head dimension."
    # ...
}
```

The recommended docstring layout is a summary line, a blank line, and optional
`Args:` and `Returns:` sections. Tools may parse these sections for tooltips
and skeleton docs.

---

## 15. Tool mapping

### 15.1 Graph model

An elaborated model is a hierarchical graph:

| SiNND construct   | Graph element                                               |
|-------------------|-------------------------------------------------------------|
| op call, operator | **node** (atomic)                                           |
| layer call        | **sub-graph node** (collapsible, expands to the layer body) |
| tensor value      | **edge**, labelled with name and shape when known           |
| `param` / `state` | optional small input node attached to its owner             |
| `let` instance    | sub-graph or node with a shared-instance identity           |
| `for`             | frame `× n`, or unrolled copies                             |
| `scan` / `while`  | loop frame with carried back-edges and stacked outputs      |
| `cond`            | frame with one lane per branch                              |
| `group`           | visual cluster                                              |

Nodes get hierarchical, stable ids: the id of the enclosing body, `/` and a
segment, e.g. `ResNet18/Stem/x#2` or `Encoder/for[3]/Block/x#2`. The model
body has the model name as id.

- A layer call is a sub-graph node named after its callee (`Block`). A call
  of a `let`-bound instance is named after the instance (`enc`, `blocks[3]`).
  The body of the layer has the id of the node.
- An op call or operator that is the whole right side of a single-target
  assignment is named after the target: `x = ReLU(y)` gives `x`. Other op
  calls and operators are named after their op (`Add`, `MatMul`, `Index` for
  indexing, `Const` for a static scalar used as a tensor), and so are calls
  with several outputs (`LSTMCell`). A call of a `let`-bound op instance that
  names no target is named after the instance.
- A segment that repeats in a body is numbered: `x`, `x#2`, `x#3`. Every tensor
  binding counts, also one that names no node and the inputs of a layer, so the
  first rebinding of an input `x` is `x#2` (§6.2).
- A `for` is a frame `for` with one segment per iteration, `for[0]`,
  `for[1]`, ... `scan` and `while` bodies add `scan` and `while`, the lanes of
  a `cond` `cond[0]`, `cond[1]`, ... (a `cond` without `else` has a last lane
  that passes the values through). They are numbered like other segments: the
  second `for` of a body is `for#2`, with the iterations `for#2[0]`, ...
- Counters run per body: the model, a layer call, a `for` iteration, a `scan`
  or `while` body and a `cond` lane. A `group` adds its title as a segment but
  keeps counting in its body. The nodes of an annotated statement that form a
  cluster (§13) keep their ids; the cluster is `@cluster`.
- A `param` or `state` of a layer body is named like a binding. Those of an op
  call are named after the node and the parameter (`ResNet18/Stem/Conv/weight`);
  those of a `let`-bound op instance after the instance (`GPT/embed/weight`).

### 15.2 Skeleton export

- Each `op` becomes an implementation stub: a constructor with the
  hyper-parameters, parameter/state allocations from the declared shapes, and
  a `forward`-style method with the tensor inputs/outputs and shapes in its
  docs. The body is left to the implementer.
- Each `layer` / `model` becomes a class whose constructor instantiates the
  sub-layers and whose forward method follows the body. Tools may emit this
  fully, since the body is known.
- Shape symbols that parameter shapes need but that only come from input
  shapes (e.g. `C` in `[out, C, k, k]`) become constructor arguments or lazy
  initialization, depending on the target.

Illustration (PyTorch-flavored target):

```sinnd
op DeformConv(x: [N, C, H, W], offset: [N, 2 * kernel * kernel, H, W];
              out: int, kernel: int = 3)
    -> (y: [N, out, H, W]) {
    """Deformable convolution v2 (stride 1, same padding)."""
    param weight: [out, C, kernel, kernel]
    param bias: [out]
}
```

```python
class DeformConv(Module):
    """Deformable convolution v2 (stride 1, same padding)."""

    def __init__(self, C: int, *, out: int, kernel: int = 3):
        self.weight = Parameter(shape=(out, C, kernel, kernel))
        self.bias = Parameter(shape=(out,))

    def forward(self, x, offset):
        """x: [N, C, H, W], offset: [N, 2*kernel*kernel, H, W] -> y: [N, out, H, W]"""
        raise NotImplementedError
```

### 15.3 Rewriting for inspection

Imported and hand-flattened models are long chains of ops. Tools may show
them with **rewrite rules**: every subgraph of the elaborated graph that
computes the same as a rule is shown as a call of the rule. Rewriting only
changes how the graph is shown and dumped. It never changes the model, and
exporters never rewrite.

A rule is a `layer` marked `@rewrite` in a file the tool is given (e.g.
`sinnd-viz --rewrite rules.sinnd`). The body is the pattern, the layer is the
replacement:

```sinnd
@rewrite
layer Dense(x: [B..., I]; out: int, use_bias: bool = true) -> (y: [B..., out]) {
    """Matrix product and bias."""
    param weight: [I, out]
    y = x * weight
    if use_bias {
        param bias: [out]
        y = y .+ bias
    }
}
```

- **Pattern.** The ops, operators, indexing and layer calls of the body must
  meet nodes of the same op or layer with the same wiring. Static arguments,
  static operands, declared shapes (of inputs, outputs, bindings, `param` and
  `state`) and the conditions of static `if`s solve the hyper-parameters;
  hyper-parameters left open take their defaults, and so do layer-valued
  ones (§9.3). A rule may call the layer of another rule.
- **Check.** The rule is elaborated with the solved hyper-parameters and the
  input shapes of the match. It matches only if this succeeds, `assert`s and
  declared shapes included, and gives the matched nodes back node by node:
  the same ops and layers with the same hyper-parameters, indices and
  constants, `param`s and `state`s of the same shapes, the same edges. Calls
  of shared (`let`-bound) instances are never matched.
- **Boundary.** The matched nodes lie in one body: the model, a layer, a loop
  body, a `cond` lane, a group or a cluster. No value computed inside the
  match is read outside it, also not as an output of a body or of the model:
  only the rule outputs leave it, and they are read only after its last node.
  The `param`s and `state`s of the match are read by it alone. Tensors that
  other nodes share therefore stay visible.
- **Restrictions.** A rule body consists of single-target assignments, shape
  assertions, `param`, `state`, `let`, `assert`, static `if` and docstrings, and
  the rule has no variadic inputs or outputs. Other constructs are errors, as is
  `@rewrite` on an `op` or `model`.
- **Replacement.** A match becomes a layer node of the rule in the place of
  its last node. Its inputs are the rule inputs, its outputs the rule
  outputs, its children the matched nodes in body order, `param`s and
  `state`s included: nothing is fused or dropped. Other nodes between the
  matched ones read none of its results; they stay before it. The node is named like a
  call of the rule (§15.1) and numbered in body order (`Dense`, `Dense#2`);
  the matched nodes get the ids of the elaborated rule below it
  (`M/Dense/y`). Member paths do not change. The node is annotated
  `@note("rewritten")` and drawn collapsed, unless the rule has `@collapsed`
  or `@expanded`.
- **Order.** Rules with more statements are tried first, equal ones in file
  order. Within a body, matches are searched from the last node to the first.
  Passes repeat until nothing changes, so a rule that calls another rule
  matches after it. A rule is not matched again inside its own nodes.

---

## 16. Examples

### 16.1 ResNet-18

```sinnd
import std.nn

layer BasicBlock(x: [N, C, H, W]; out: int, stride: int = 1)
    -> (y: [N, out, H / stride, W / stride]) {
    """Two 3x3 convolutions with an identity or projection shortcut."""
    h = ReLU(BatchNorm(Conv(x, out=out, kernel=3, stride=stride, pad=1)))
    h = BatchNorm(Conv(h, out=out, kernel=3, pad=1))
    skip = x
    if stride != 1 || out != C {
        @label("downsample")
        skip = BatchNorm(Conv(x, out=out, kernel=1, stride=stride))
    }
    y = ReLU(h + skip)
}

model ResNet18(img: [N, 3, 224, 224]; classes: int = 1000) -> (logits: [N, classes]) {
    """ResNet-18 image classifier."""
    @collapsed group "Stem" {
        x = ReLU(BatchNorm(Conv(img, out=64, kernel=7, stride=2, pad=3)))
        x = MaxPool(x, kernel=3, stride=2, pad=1)
    }
    for (width, stride) in zip((64, 128, 256, 512), (1, 2, 2, 2)) {
        x = BasicBlock(x, out=width, stride=stride)
        x = BasicBlock(x, out=width)
    }
    x = GlobalAvgPool(x)          # [N, 512]
    logits = Linear(x, out=classes)
}
```

### 16.2 Attention and a GPT-style model with tied embeddings

```sinnd
import std.nn

@repeat(heads)
layer Attention(x: [N, T, D]; heads: int, causal: bool = false) -> (y: [N, T, D]) {
    """Multi-head scaled dot-product self-attention."""
    assert D % heads == 0, "heads must divide D"
    let Dh = D / heads
    q = Rearrange(Linear(x, out=D), [N, T, (heads, Dh)], [N, heads, T, Dh])
    k = Rearrange(Linear(x, out=D), [N, T, (heads, Dh)], [N, heads, T, Dh])
    v = Rearrange(Linear(x, out=D), [N, T, (heads, Dh)], [N, heads, T, Dh])
    s = q * k' / √Dh                                   # [N, h, T, T]
    if causal {
        s = s .+ CausalMask(T)                         # [T, T], broadcast
    }
    a = Softmax(s, axis=-1) * v                        # [N, h, T, Dh]
    y = Linear(Rearrange(a, [N, heads, T, Dh], [N, T, (heads, Dh)]), out=D)
}

layer Block(x: [N, T, D]; heads: int, causal: bool = false, act: layer = GELU)
    -> (y: [N, T, D]) {
    """Pre-norm transformer block."""
    x = x + Attention(LayerNorm(x), heads=heads, causal=causal)
    y = x + MLP(LayerNorm(x), hidden=4D, act=act)
}

model GPT(@dtype(:int64) tokens: [N, T];
          vocab: int = 50257, dim: int = 768, depth: int = 12, heads: int = 12,
          context: int = 1024)
    -> (logits: [N, T, vocab]) {
    """Decoder-only language model with tied input/output embeddings."""
    let embed = Embedding(; num=vocab, dim=dim)
    param pos: [context, dim]
    """Learned positional embedding table."""
    assert T <= context, "sequence longer than context"

    x = embed(tokens) .+ pos[0:T, :]
    for i in 0:depth {
        x = Block(x, heads=heads, causal=true)
    }
    x = LayerNorm(x)
    logits = x * embed.weight'                         # weight tying
}
```

### 16.3 LSTM layer via `scan`

```sinnd
import std.nn

layer LSTMLayer(x: [N, T, I]; hidden: int)
    -> (ys: [N, T, hidden], h: [N, hidden], c: [N, hidden]) {
    """Single-layer LSTM over the time axis; returns all hidden states and the final state."""
    let cell = LSTMCell(; hidden=hidden)
    h = zeros([N, hidden])
    c = zeros([N, hidden])
    ys = scan xt in x, axis=1 {
        (h, c) = cell(xt, h, c)
        yield h
    }
}
```

### 16.4 Custom recurrent cell written in SiNND

```sinnd
layer MinimalGRUCell(x: [N, I], h: [N, H]) -> (h_new: [N, H]) {
    """Minimal gated recurrent unit."""
    param Wz: [I, H]
    param Uz: [H, H]
    param Wh: [I, H]
    param Uh: [H, H]
    z = sigmoid(x * Wz + h * Uz)
    h_tilde = tanh(x * Wh + (z .* h) * Uh)
    h_new = (1 - z) .* h + z .* h_tilde
}
```

### 16.5 Greedy decoding via `while` (simplified)

```sinnd
import std.nn

model GreedyDecode(memory: [N, S, dim], @dtype(:int64) bos: [N];
                   dim: int = 512, vocab: int = 32000, eos: int = 2, max_len: int = 128)
    -> (tokens: [N, _]) {
    let decoder = TransformerDecoder(; dim=dim, vocab=vocab, depth=6)
    tok = bos
    done = full([N], false)
    tokens = while !All(done), max=max_len, axis=1 {
        logits = decoder(tok, memory)                  # [N, vocab]
        tok = ArgMax(logits, axis=-1)                  # [N]
        done = done .| (tok .== eos)
        yield tok
    }
}

layer TransformerDecoder(tok: [N], memory: [N, S, D]; dim: int, vocab: int, depth: int = 6)
    -> (logits: [N, vocab]) {
    """One decoding step: embeds the current token and attends to the encoder memory."""
    x = Embedding(tok, num=vocab, dim=dim)             # [N, dim], dim must equal D
    for i in 0:depth {
        x = x + CrossAttention(LayerNorm(x), memory)
        x = x + MLP(LayerNorm(x))
    }
    logits = Linear(LayerNorm(x), out=vocab)
}

layer CrossAttention(x: [N, D], memory: [N, S, D]) -> (y: [N, D]) {
    """Single-head attention of one query per batch element over the memory."""
    q = Unsqueeze(Linear(x, out=D), axis=1)            # [N, 1, D]
    k = Linear(memory, out=D)                          # [N, S, D]
    v = Linear(memory, out=D)
    a = Softmax(q * k' / √D, axis=-1) * v              # [N, 1, D]
    y = Squeeze(a, axis=1)
}
```

### 16.6 Feature pyramid with `for … yield`

```sinnd
import std.nn

layer FPN(x: [N, C, H, W]; widths: (int...) = (64, 128, 256, 512), out: int = 256)
    -> (p: [N, out * len(widths), H / 4, W / 4]) {
    feats = for w in widths {
        x = DownStage(x, out=w)
        yield x
    }
    outs = for f in feats {
        yield Resize(Conv(f, out=out, kernel=1), size=(H / 4, W / 4))
    }
    p = Concat(outs..., axis=1)
}

layer DownStage(x: [N, C, H, W]; out: int) -> (y: [N, out, H / 2, W / 2]) {
    """Halves the resolution with a strided 3x3 convolution."""
    y = ReLU(BatchNorm(Conv(x, out=out, kernel=3, stride=2, pad=1)))
}
```

---

## Appendix A. Grammar (EBNF sketch)

```ebnf
file        = { NL | import } { NL | definition } ;
import      = "import" module [ "as" IDENT | ":" IDENT { "," IDENT } ] NL ;
module      = IDENT { "." IDENT } | STRING ;

definition  = { annotation [ NL ] } ( "model" | "layer" | "op" ) IDENT signature
              [ block ] ;          (* block may be omitted only for "op" *)
signature   = "(" [ inputs ] [ ";" [ hparams ] ] ")" [ NL ] "->" outputs ;
inputs      = input { "," input } ;
input       = { annotation } IDENT [ "..." ] [ ":" shape ] [ "=" "nothing" ] ;
hparams     = hparam { "," hparam } ;
hparam      = IDENT ( ":" type [ "=" expr ] | "=" expr ) ;
outputs     = output | "(" output { "," output } ")" ;
output      = IDENT "..." | IDENT [ ":" shape ] ;   (* "..." only in "op" *)

type        = basetype { "|" basetype } ;
basetype    = "int" | "float" | "bool" | "string" | "shape" | "array" | "layer"
            | "enum" "(" SYMBOL { "," SYMBOL } ")"
            | "(" type "," [ type { "," type } ] ")"   (* tuple *)
            | "(" type "..." ")"
            | "(" type ")" ;                           (* grouping *)

shape       = "[" [ dim { "," dim } ] "]" ;
dim         = expr | "_" | "..." | IDENT "..." ;

block       = "{" { NL } [ statement { NL { NL } statement } { NL } ] "}" ;
statement   = { annotation [ NL ] } ( docstring | letstmt | paramstmt | assign
                             | shapedecl | ifstmt | condstmt | loop
                             | yieldstmt | groupstmt | assertstmt ) ;
docstring   = STRING ;
letstmt     = "let" pattern "=" ( expr | forloop ) ;
assertstmt  = "assert" expr [ "," STRING ] ;
paramstmt   = ( "param" | "state" ) IDENT [ ":" shape ] ;
assign      = targets [ ":" shape ] "=" ( expr | loop ) ;
targets     = target | "(" target { "," target } ")" ;
target      = IDENT | "_" ;
pattern     = IDENT | "(" pattern { "," pattern } ")" ;
shapedecl   = IDENT ":" ( shape | expr ) ;   (* expr: shapes of a variadic output *)
ifstmt      = "if" expr block [ "else" ( ifstmt | block ) ] ;
condstmt    = "cond" expr block [ "else" ( condstmt | block ) ] ;
loop        = forloop | scanloop | whileloop ;
forloop     = "for" pattern "in" expr block ;
scanloop    = "scan" pattern "in" expr { "," option } block ;
whileloop   = "while" expr { "," option } block ;
option      = IDENT "=" expr ;
yieldstmt   = "yield" ( expr | "(" expr { "," expr } ")" ) ;
groupstmt   = "group" STRING block ;
annotation  = "@" IDENT [ "(" [ args ] ")" ] ;   (* "(" directly after IDENT *)

expr        = (* precedence climbing per §8.3; the exponent of "^" is a prefix-level operand *) ;
postfix     = primary { "(" [ args ] ")" | "[" indices "]" | "." IDENT | "'" } ;
primary     = NUMBER | STRING | SYMBOL | "true" | "false" | "nothing" | "end"
            | IDENT | "(" expr ")" | tuple | shape ;
tuple       = "(" [ expr "," [ expr { "," expr } ] ] ")" ;
args        = arg { "," arg } [ ";" [ named { "," named } ] ]
            | ";" [ named { "," named } ] ;
arg         = expr [ "..." ] | kwarg ;
kwarg       = ( IDENT | KEYWORD ) "=" expr ;
named       = kwarg | IDENT ;                  (* IDENT: short for IDENT "=" IDENT *)
indices     = index { "," index } ;
index       = expr | ":" | "..." | expr ":" expr [ ":" expr ] ;
```

---

## Appendix B. Initial standard library (outline)

The standard library is written in SiNND under `std/`: mostly `op`
declarations, plus a few `layer`s such as `MLP` and `MultiHeadAttention`. The
spec only fixes the module names and the core list below. Signatures and
semantics are defined in the stdlib files. The decompositions that exporters
use (`doc/sinnd-interop.md` §4.4) are layers in `std/decomp/`; they cannot be
imported. The op `Rearrange` (§7.5) is a builtin, like the static functions
of §6.4, and no definition of a module.

**`std.core`** (implicitly imported)
- Operator ops: `Add Sub Mul Div Pow Neg MatMul Transpose Equal NotEqual Less
  LessEqual Greater GreaterEqual Not And Or`
- Integer arithmetic and bits: `FloorDiv Mod BitwiseAnd BitwiseOr BitwiseXor
  BitwiseNot BitShift`
- Elementwise math (lower-case, also usable on static scalars, §6.4):
  `exp log sqrt abs sin cos tanh sigmoid atan atan2 floor ceil round sign min max`, and the
  tensor-only `Erf`
- Constructors: `zeros ones full arange zeros_like ones_like const`
- Random: `random_uniform random_normal random_uniform_like random_normal_like`
- Shape and indexing: `Reshape Permute Flatten Squeeze Unsqueeze Expand Concat
  Stack Split Slice Gather GatherElements ScatterND Shape Where Trilu`
- Reductions and selection: `Sum Mean Max Min CumSum ArgMax ArgMin TopK ArgSort Unique All
  Any`
- Linear algebra: `Det Inverse`
- Misc: `Identity`

**`std.nn`**
- Linear and embedding: `Linear Embedding`
- Convolution and pooling (any number of spatial dims): `Conv ConvTranspose Convolve
  ConvolveTranspose DeformConv MaxPool MaxPoolIndexed MaxUnpool AvgPool GlobalAvgPool Resize
  GridSample`
- Image and voxel helpers: `Pad VoxelNeighbors SubmanifoldConv3d PatchEmbed PixelShuffle
  PixelUnshuffle`
- Detection: `RoiPool RoiAlign NonMaxSuppression`
- Normalization: `BatchNorm LayerNorm GroupNorm InstanceNorm RMSNorm LocalResponseNorm
  L2Normalize`
- Activations: `ReLU LeakyReLU ELU PReLU GELU QuickGELU SiLU Sigmoid HardSigmoid HardSwish
  Softplus Mish Tanh Softmax LogSoftmax`
- Regularization: `Dropout`
- Attention: `MultiHeadAttention ScaledDotProductAttention CausalMask AlibiBias
  RotaryEmbedding RotaryCache SinusoidalPositions RelativePositionBuckets
  RelativePositionBias RelativeShift MultiScaleDeformableAttention`
- Recurrent: `RNNCell GRUCell LSTMCell RNN GRU LSTM`
- Fourier transforms: `DFT RFFT IRFFT STFT ISTFT`
- State space and linear recurrences: `SelectiveScan DeltaRule GatedLinearAttention`
- Diffusion: `TimestepEmbedding Modulation Modulate`
- Graphs: `SegmentReduce SegmentSoftmax`
- Time series: `SeriesDecomposition SeriesNorm`
- Composite helpers: `MLP GatedMLP MixtureOfExperts`

---

## Appendix C. Design decisions and open questions

### C.1 Decisions

| Topic                            | Decision                                                                                                                               |
|----------------------------------|----------------------------------------------------------------------------------------------------------------------------------------|
| Syntax family                    | Brace-delimited, C-like blocks                                                                                                         |
| Operators                        | Julia conventions with guard rails (§8)                                                                                                |
| Weights                          | Implicit in ops/layers, optionally declared with `param`                                                                               |
| Op levels                        | High-level layers plus primitives. Custom ops via `op`, composites via `layer`                                                         |
| Signatures                       | Julia-style `;` split between tensors and hyper-parameters                                                                             |
| Indexing                         | 0-based, half-open ranges, negative indices                                                                                            |
| Bindings                         | Rebinding allowed. `=` for tensors, `let` for static values                                                                            |
| Shapes                           | Optional, positional, symbolic. Checked and inferred                                                                                   |
| Weight sharing                   | Direct call = fresh instance, `let` instance = shared                                                                                  |
| Loops                            | `for` (static), `scan` (sequence), `while` (dynamic). Implicit carry and `yield`                                                       |
| Conditionals                     | `if` (static), `cond` (dynamic)                                                                                                        |
| Enums                            | Julia symbols `:same`                                                                                                                  |
| Higher-order                     | `layer`-typed hyper-parameters                                                                                                         |
| Modules                          | Many definitions per file. `model` marks entry points. `import`                                                                        |
| Docs                             | Python-style `#` comments and docstrings                                                                                               |
| Chart hints                      | Layer hierarchy, `group` blocks, `@annotations`                                                                                        |
| Train/infer modes                | Out of scope                                                                                                                           |
| Member access                    | Paths through `let`-bound instances down to a `param`/`state` (`enc.embed.weight`)                                                     |
| Non-learnable tensors            | `state` keyword, paired with `param`                                                                                                   |
| Dot-call `f.(x)`                 | Not supported. Elementwise ops are elementwise by declaration                                                                          |
| Unicode formatting               | Formatters preserve what the author wrote                                                                                              |
| ONNX/NNEF interop                | Specified in a separate document (`doc/sinnd-interop.md`)                                                                              |
| Complex output shapes            | Computed with static code in the `op` body. Data-dependent dims are `_`                                                                |
| Shape symbols                    | Bound by first use. No explicit declaration syntax                                                                                     |
| Symbolic dims                    | Static but may stay symbolic. Lowered to runtime shape queries in tensor ops. Static control needs concrete values (§7.4)              |
| Positional args                  | Tensor inputs first, then hyper-parameters in order. A leading `;` makes a layer value (§9.1)                                          |
| `*` / `+` / `/` dispatch         | Decided by static kind: "scalar" means a static value. tensor·tensor is always `MatMul` (§8.1)                                         |
| Shared-instance shapes           | Bound at first application. Later applications must unify (§9.2)                                                                       |
| Hparam in input shape            | Refers to the hparam: checked if given, inferred otherwise (§5.1, §7.2)                                                                |
| Visibility                       | `_`-prefixed names are private. Imports are not re-exported (§4)                                                                       |
| Recursion                        | Allowed if it terminates statically (§5.4)                                                                                             |
| Assertions                       | Static `assert` statement (§12.9)                                                                                                      |
| Typing                           | Tensor element types are untyped. Static values are strictly typed, with only int→float and scalar→tuple conversions (§5.2)            |
| Multi-node annotations           | Form an implicit cluster (§13)                                                                                                         |
| Instance tuples                  | A `let`-bound `for` that yields layer values gives a tuple of shared instances (§12.5)                                                 |
| `scan` reverse                   | Outputs are stacked at their original positions (§12.6)                                                                                |
| Overloaded math names            | Dispatch by argument kind, static or tensor (§6.4)                                                                                     |
| Tensor constants                 | `const(...)` built from nested static tuples (§6.5)                                                                                    |
| Namespaces                       | One namespace per definition. `let` names are immutable (§6.1)                                                                         |
| Input order                      | Required, then optional, then variadic (§5.1)                                                                                          |
| Variadic input shapes            | Apply per element. Symbols unify across elements (§5.1)                                                                                |
| Multi-output to one target       | Error. Destructure, discard with `_`, or select with `.name` (§9.1)                                                                    |
| Calling layer values             | Tensor arguments only. No call-site hyper-parameters (§9.3)                                                                            |
| `cond` shape merge               | Differing dims become `_`. Rank mismatch is an error (§12.3)                                                                           |
| Stray string literals            | Warning, treated as a comment (§14)                                                                                                    |
| Element type hints               | Optional `@dtype` annotation on model inputs, non-semantic (§13)                                                                       |
| Op shape rules over dims         | Static `for` with `yield` and the helpers `broadcast`, `dims`, `remove` in op bodies (§5.3, §6.4)                                      |
| Variable output count            | One variadic op output; the body declares its element shapes (§5.1, §5.3)                                                              |
| Constant tensors                 | Hyper-parameter type `array` for `const` (§5.2, §6.5)                                                                                  |
| Splats in shapes                 | One `...`/`X...` in input shapes; other shapes splat bound values freely (§7.1)                                                        |
| Infinity                         | Predefined static float `inf`; static floats follow IEEE 754 (§6.4)                                                                    |
| Keyword argument names           | A keyword before `=` names an argument, for annotations such as `@onnx_attr(group=...)` (§9.1)                                         |
| Scalar for `(T...)`              | Promoted to a one-element tuple (§5.2)                                                                                                 |
| Static scalars for tensor inputs | Accepted as constants, like in operator expressions (§6.1)                                                                             |
| `=` with a static value          | Error; `let` binds static values, `const(...)` makes constant tensors (§6.1)                                                           |
| Dotted operators on statics      | Error; at least one operand is a tensor (§8.1)                                                                                         |
| Builtin functions                | Rank like `std.core` names; shadowing warns (§6.4)                                                                                     |
| Argument order                   | Positional before named (§9.1)                                                                                                         |
| `name: shape`                    | Asserts a bound tensor; declares an output in an `op` (§6.3)                                                                           |
| Outputs named like inputs        | Must be rebound in the body (§5.1)                                                                                                     |
| `param` placement                | Body, static `if` and groups; not in loops or `cond` (§10)                                                                             |
| Unbound loops with `yield`       | Error, as is a bound loop without `yield` (§12.4)                                                                                      |
| Static `%`                       | Floored remainder with the sign of the divisor (§6.4)                                                                                  |
| Integer `^`                      | Needs an exponent `>= 0`; a float base allows negative ones (§6.4)                                                                     |
| `zip` lengths                    | Must be equal (§6.4)                                                                                                                   |
| Static slice bounds              | Within the tuple or shape; out of range is an error (§11)                                                                              |
| Tensor index bounds              | Within an axis of concrete size, like tuples (§11)                                                                                     |
| Rank-1 left operand of `*`       | No row dim, as in NumPy (§8.1)                                                                                                         |
| Shape symbols in guard rails     | Two different shape symbols are different dims for `*`, `+`, `-` (§8.1)                                                                |
| Stable ids                       | Layer calls by callee, op nodes by binding target or op name, numbered per body; numbered `for`/`scan`/`while`/`cond` segments (§15.1) |
| ONNX names of imports            | `@onnx_name` keeps the names of graph inputs and weights that member paths cannot reproduce (§13)                                      |
| Rewriting for inspection         | `@rewrite` layers are patterns and replacements; matches become collapsed layer nodes (§15.3)                                          |
| Rearranging axes                 | Builtin `Rearrange(x, from, to)` with shape patterns; unbound names of `from` bind, a repeated name is an error (§7.5)                 |
| Passing a value under its name   | A bare name after `;` in a call is short for `name=name` (§9.1)                                                                        |

### C.2 Open questions

None at the moment.
