---
name: MACE
authors: [Ilyes Batatia, Dávid Péter Kovács, Gregor N. C. Simm, Christoph Ortner, Gábor Csányi]
organization: [University of Cambridge, ENS Paris-Saclay, University of British Columbia]
published: 2022-06-15
venue: NeurIPS 2022
field: science
fields: [graph]
tags: [graph, equivariant, message-passing, molecules, materials, force-field, spherical-harmonics]
parameters:
  MACE L=2 (paper): 2.80M
  MACE L=0 (paper): 1.38M
  MACE-MP-0 small: 3.85M
  MACE-MP-0 medium: 4.69M
  MACE-MP-0 large: 5.73M
license: MIT
sinnd: faithful
---

# MACE

MACE predicts energies and forces of atoms. Its messages contain products of up to three neighbors
at once and so see angles directly, which makes two layers enough where others need five. MACE-MP-0,
trained on 89 elements, works as a ready-made force field for many materials.

## Purpose and applications

Simulations of atoms need forces for millions of steps, too many for quantum mechanics. Networks
such as NequIP are accurate but slow: a message depends on one pair of atoms, so angles and larger
patterns take many layers, and each layer extends the region an atom depends on. That also makes it
hard to split a simulation over several computers.

MACE is used as a force field for molecules, liquids and solids. Its pre-trained models run without
further training or are fine-tuned with little data.

## Key innovations

- **Messages of several bodies** (Eq. 10 and 11): the sum over the neighbors is multiplied by itself
  up to three times. This equals a sum over all triples of neighbors, but passes over the neighbors
  only once.
- **Two layers instead of five** (§5.1): the errors on 3BPA no longer fall after two layers.
- **Equivariant products**: features are vectors and higher tensors that turn with the molecule;
  Clebsch-Gordan coefficients combine them so that the results turn along.
- **Weights per element, not per combination** (§5.2): channels carry the element, so the cost does
  not depend on the number of elements.

## Architecture

Reference variant: the model of the paper for acetylacetone (3 elements, `L = 2`), for `G`
structures with `V` atoms in total and `E` ordered pairs closer than 5 Å. `L` is the highest degree
of the features that are passed on.

| Stage | Operation | Output shape |
|---|---|---|
| Atoms | embedding of the element | `[V, 256, 1]` |
| Pairs | 8 Bessel functions of the distance with a smooth cutoff; spherical harmonics of degree 0 to 3 of the direction | `[E, 8]`, `[E, 16]` |
| Layer 1: messages | features times harmonics times a function of the distance, sum over the neighbors | `[V, 256, 16]` |
| Layer 1: products | one, two and three factors, weights per element; plus the old features | `[V, 256, 9]` |
| Layer 2 | the same, but features of degree 0 to 2 are coupled with the harmonics; result of degree 0 only | `[V, 256, 1]` |
| Energy per atom | linear after layer 1; dense with 16 units after layer 2; plus a value per element | `[V, 1]` |
| Output | sum over the atoms | `[G]` |

A feature of **degree** `l` has `2l + 1` components that mix when the molecule turns: 0 is a number,
1 a vector.

A **coupling** takes two features of degree `a` and `b` and gives one of degree `c`. The products of
three factors couple the first two, then the result with the third. Each way to do so has its own
weight per element and channel: 23 ways for a result of degree 0, 51 for degree 1 and 65 for degree
2.

The first layer is cheap, since the features of an element have degree 0 only.

## Features

- **Input:** elements, positions and pairs of neighbors; for crystals the offsets of neighbors in
  other cells.
- **Output:** energy; forces are its negative derivative.
- **Reach:** two layers with a cutoff of 5 Å see 10 Å, with 6 Å in MACE-MP-0 12 Å.
- **Degree of the features:** `L = 0` is fastest, `L = 2` most accurate.
- **Checkpoints:** many. MACE-MP-0 and MPA-0 for materials are under the MIT license, MACE-OFF for
  organic molecules and some others under the Academic Software License.

## Compute and data

- **rMD17:** 950 training examples per molecule. Force errors from 0.3 (benzene) to 6.6 meV/Å
  (aspirin), where NequIP has 0.3 and 8.2.
- **3BPA:** trained at 300 K. At 1200 K the root mean square error of the forces is 62.0 meV/Å for
  `L = 2`, 67.8 for `L = 1` and 81.6 for `L = 0`, against 86.4 for NequIP and 81.1 for BOTNet in the
  same code.
- **Speed:** forces in 24.3 ms for `L = 2`, 17.5 ms for `L = 1` and 10.5 ms for `L = 0` on an A100;
  NequIP takes 103.5 ms.
- **Training:** 2 to 6 hours on one A100, Adam with 5 structures per batch; the loss of the forces
  counts 1,000 times that of the energy.
- **MACE-MP-0:** about 1.5 million structures of the Materials Project, 100 epochs, about 2,600 GPU
  hours on H100 for the medium model. Mean errors of 18 meV per atom and 39 meV/Å.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| NequIP | 2021 | equivariant messages of single pairs, 5 layers | — |
| BOTNet | 2022 | NequIP without nonlinear updates, so that the number of bodies per layer is known | — |
| MACE, `L = 0` | 2022 | only numbers are passed on; `equivariance=0` | — |
| MACE-MP-0 | 2023 | 89 elements, 128 channels; small, medium and large have `L` = 0, 1 and 2; `elements=89, dim=128, basis=10, cutoff=6.0` | — |
| MACE-OFF | 2023 | organic molecules with 10 elements | — |
| MACE-MP-0b to MPA-0 | 2024 | transformed distances and a repulsion for very close atoms; more crystals for MPA-0 | — |

## Lineage

- **Predecessors:** NequIP, BOTNet, the atomic cluster expansion, [SchNet](schnet.md),
  [Message Passing Neural Network](mpnn.md).
- **Successors:** MACE-MP-0, MACE-OFF.

## Strengths and weaknesses

### Strengths

- Accurate far from the training data, such as at 1200 K after training at 300 K.
- Four to ten times faster than NequIP in the same code.
- Two layers keep the region of influence small, so large simulations can be split.
- Pre-trained models for most of the periodic table.

### Weaknesses

- The mathematics of couplings is hard to implement; most code relies on the library e3nn.
- Ignores everything beyond the reach of two layers, such as electric forces over long distances.
- NequIP and Allegro are on a par or better for some molecules of rMD17, such as naphthalene.
- Weights grow with the number of elements: those per element are over 90% of MACE-MP-0 small.

## SiNND

```sinnd
import std.nn

# --- geometry: spherical harmonics and their products ---

layer SphericalHarmonics(direction: [P, 3]; degree: int) -> (y: [P, H]) {
    """
    Real spherical harmonics of unit vectors for all degrees `l` up to `degree`, `2l + 1` values each, so that degree
    `l` is in the columns `l^2` to `(l + 1)^2`. The squares of a degree sum to `2l + 1`. Order and axes are those of e3nn.
    """
    let H = (degree + 1)^2
    x = direction[:, 0]
    height = direction[:, 1]
    z = direction[:, 2]
    cosine = ones([P])
    sine = zeros([P])
    (cosines, sines, columns) = for m in 0:degree + 1 {
        if m > 0 {
            let scale = sqrt((2m + 1.0) / ifelse(m == 1, 1, 2m))
            turned = scale * (z .* cosine - x .* sine)
            sine = scale * (z .* sine + x .* cosine)
            cosine = turned
        }
        p = ones([P])
        below = zeros([P])
        column = for l in m:degree + 1 {
            if l > m {
                let back = sqrt(((l - 1.0)^2 - m^2) / (4.0 * (l - 1)^2 - 1))
                next = sqrt((4.0 * l^2 - 1) / (l^2 - m^2)) * (height .* p - back * below)
                below = p
                p = next
            }
            yield p
        }
        yield (cosine, sine, column)
    }
    degrees = for l in 0:degree + 1 {
        values = for i in 0:2l + 1 {
            let m = abs(i - l)
            if i < l {
                wave = sines[m]
            } else {
                wave = cosines[m]
            }
            yield columns[m][l - m] .* wave
        }
        yield Stack(values..., axis=1)
    }
    y = Concat(degrees..., axis=1)
}

layer SphereGrid(; degree: int) -> (harmonics: [P, H], along: [P, H], down: [P, H], weight: [P]) {
    """
    Points on half a sphere with weights, Gauss-Legendre in height and uniform around, the harmonics there and
    their slopes along and across the circles of equal height. Sums over the points give integrals of products of
    three harmonics without error, up to a total degree of 11.
    """
    let rings = 3
    let count = 11
    let P = rings * count
    let H = (degree + 1)^2
    height = const((0.23861918608319690, 0.66120938646626451, 0.93246951420315203))
    share = const((0.46791393457269105, 0.36076157304813861, 0.17132449237917035)) / count
    radius = sqrt(1.0 - height .* height)
    angle = arange(count, step=1.0) * (2 * 3.141592653589793 / count)
    x = Unsqueeze(radius, axis=1) .* sin(angle)
    z = Unsqueeze(radius, axis=1) .* cos(angle)
    heights = Expand(Unsqueeze(height, axis=1), shape=[rings, count])
    harmonics = SphericalHarmonics(Reshape(Stack(x, heights, z, axis=2), shape=[P, 3]); degree)
    weight = Reshape(Expand(Unsqueeze(share, axis=1), shape=[rings, count]), shape=[P])
    level = Reshape(heights, shape=[P])
    (alongs, downs) = for l in 0:degree + 1 {
        (a, d) = for i in 0:2l + 1 {
            let m = i - l
            slope = l * level .* harmonics[:, l^2 + i]
            if abs(m) < l {
                slope = slope - sqrt((2l + 1.0) / (2l - 1) * (l^2 - m^2)) * harmonics[:, (l - 1)^2 + i - 1]
            }
            yield (-m * harmonics[:, l^2 + 2l - i], slope ./ (1.0 - level .* level))
        }
        yield (Stack(a..., axis=1), Stack(d..., axis=1))
    }
    along = Concat(alongs..., axis=1)
    down = Concat(downs..., axis=1)
}

layer CouplingTable(harmonics: [P, H], along: [P, H], down: [P, H], weight: [P]; a: int, b: int, c: int)
    -> (table: [A, B, C]) {
    """
    Clebsch-Gordan coefficients that couple degree `a` and `b` into degree `c`, for real harmonics in the signs and the
    component normalization of e3nn. If `a + b + c` is even, they are the integrals of three harmonics; if it is odd, those
    of one harmonic with the cross product of the slopes of the others, whose sign is a choice of e3nn.
    """
    let A = 2a + 1
    let B = 2b + 1
    let C = 2c + 1
    let of_a = a^2:(a + 1)^2
    let of_b = b^2:(b + 1)^2
    if (a + b + c) % 2 == 0 {
        product = Unsqueeze(harmonics[:, of_a], axis=2) .* Unsqueeze(harmonics[:, of_b], axis=1)
    } else {
        let sign = ifelse(min(a, min(b, c)) == 1 && max(a, max(b, c)) > 1, -1.0, 1.0)
        product = Unsqueeze(down[:, of_a], axis=2) .* Unsqueeze(along[:, of_b], axis=1) -
            Unsqueeze(along[:, of_a], axis=2) .* Unsqueeze(down[:, of_b], axis=1)
        product = sign * product
    }
    table = Rearrange(product, [P, A, B], [(A, B), P]) * (harmonics[:, c^2:(c + 1)^2] .* Unsqueeze(weight, axis=1))
    table = Rearrange(table * sqrt(C) ./ sqrt(Sum(table .* table)), [(A, B), C], [A, B, C])
}

layer Couple(x: [N..., A], y: [N..., B], table: [A, B, C]) -> (z: [N..., C]) {
    """Product of two features, coupled by a table."""
    product = Unsqueeze(x, axis=-1) .* Unsqueeze(y, axis=-2)
    z = Reshape(product, shape=[N..., A * B]) * Rearrange(table, [A, B, C], [(A, B), C])
}

# --- normalized linear maps ---

layer Mix(x: [B..., I]; out: int, fan_in: int = I) -> (y: [B..., out]) {
    """Linear map without bias, divided by the root of the number of inputs (e3nn)."""
    y = Linear(x; out, use_bias=false) / sqrt(fan_in)
}

layer MixChannels(x: [V, C, M]; out: int, fan_in: int = C) -> (y: [V, out, M]) {
    """Mixes the channels of one degree, with the same weights for its `M` components."""
    y = Mix(x'; out, fan_in)'
}

layer MixByElement(x: [V, C, M], @dtype(:int64) atoms: [V]; elements: int) -> (y: [V, C, M]) {
    """Mixes the channels with a matrix for every chemical element."""
    param weight: [elements, C, C]
    y = (x' * Gather(weight, atoms) / sqrt(elements * C))'
}

layer NormalizedSiLU(x: [S...]) -> (y: [S...]) {
    """SiLU with a second moment of 1 for normally distributed inputs."""
    y = 1.6791767923989418 * SiLU(x)
}

# --- interaction: messages of the neighbors ---

layer RadialBasis(distance: [E]; basis: int, cutoff: float, power: int = 5) -> (y: [E, basis]) {
    """Bessel functions of the distance times a polynomial that falls smoothly to 0 at the cutoff."""
    u = distance / cutoff
    waves = sin(Unsqueeze(u, axis=1) .* (arange(basis + 1, start=1.0) * 3.141592653589793))
    let p = 1.0 * power
    envelope = 1.0 - (p + 1) * (p + 2) / 2 * u.^power + p * (p + 2) * u.^(power + 1) - p * (p + 1) / 2 * u.^(power + 2)
    envelope = Where(u .< 1.0, envelope, 0.0)
    y = sqrt(2.0 / cutoff) * waves .* Unsqueeze(envelope ./ distance, axis=1)
}

layer Interaction(h: [V, C, I], @dtype(:int64) atoms: [V], @dtype(:int64) src: [E], @dtype(:int64) dst: [E],
                  radial: [E, R], angular: [E, H], harmonics: [P, G], along: [P, G], down: [P, G], weight: [P];
                  inputs: int, outputs: int, degree: int, elements: int, neighbors: float)
    -> (a: [V, C, H], residual: [V, C, O]) {
    """
    One-particle basis (Eq. 8): the features of the source, of degree 0 to `inputs`, are coupled with the harmonics of the edge;
    every coupling and channel has its own function of the distance. The sum over the neighbors is mixed
    per degree. `residual` maps the old features of degree 0 to `outputs`.
    """
    let O = (outputs + 1)^2
    old = for l in 0:min(inputs, outputs) + 1 {
        yield MixByElement(h[:, :, l^2:(l + 1)^2], atoms; elements)
    }
    residual = Concat(old..., axis=2)
    if inputs < outputs {
        residual = Pad(residual, pads=(0, 0, 0, 0, 0, (outputs + 1)^2 - (inputs + 1)^2))
    }
    sent = for l in 0:inputs + 1 {
        yield Gather(MixChannels(h[:, :, l^2:(l + 1)^2], out=C), src)
    }
    hidden = radial
    for i in 0:3 {
        hidden = NormalizedSiLU(Mix(hidden, out=64))
    }
    degrees = for c in 0:degree + 1 {
        let counts = for a in 0:inputs + 1 {
            let row = for b in 0:degree + 1 {
                yield ifelse(c >= abs(a - b) && c <= a + b && (a + b + c) % 2 == 0, 1, 0)
            }
            yield sum(row)
        }
        total = zeros([V, C, 2c + 1])
        for a in 0:inputs + 1 {
            for b in 0:degree + 1 {
                if c >= abs(a - b) && c <= a + b && (a + b + c) % 2 == 0 {
                    table = CouplingTable(harmonics, along, down, weight; a, b, c)
                    turn = angular[:, b^2:(b + 1)^2] * Rearrange(table, [A, B, M], [B, (A, M)])
                    turn = Rearrange(turn, [E, (A, M)], [E, A, M])
                    message = sent[a] * turn .* Unsqueeze(Mix(hidden, out=C), axis=2)
                    summed = SegmentReduce(message, dst; size=V)
                    total = total + MixChannels(summed, out=C, fan_in=sum(counts) * C)
                }
            }
        }
        yield total
    }
    a = Concat(degrees..., axis=2) / neighbors
}

# --- products: messages of several bodies ---

layer WeighPaths(x: [V, K, C, M], @dtype(:int64) atoms: [V]; elements: int) -> (y: [V, C, M]) {
    """Weighted sum over the `K` ways to couple, with weights for every element and channel."""
    param weight: [elements, K, C]
    y = Sum(Unsqueeze(Gather(weight, atoms), axis=3) .* x, axes=1)
}

layer SymmetricContraction(x: [V, C, H], @dtype(:int64) atoms: [V], harmonics: [P, G], along: [P, G],
                           down: [P, G], weight: [P];
                           degree: int, outputs: int, elements: int) -> (y: [V, C, O]) {
    """
    Products of one, two and three factors `x` (Eq. 10 and 11), coupled to the degrees 0 to `outputs`. Two factors of degree
    `a` and `b` give degree `c`, which a third factor of degree `d` turns into the output. Pairs of the
    natural parity (`a + b + c` even) and of the other one are kept apart. The weights of a pair are applied before the
    third factor, which gives the same sum with fewer products.
    """
    let O = (outputs + 1)^2
    pairs = for c in 0:degree + outputs + 1 {
        kinds = for odd in 0:2 {
            ways = zeros([V, 0, C, 2c + 1])
            for a in 0:degree + 1 {
                for b in 0:degree + 1 {
                    if c >= abs(a - b) && c <= a + b && (a + b + c) % 2 == odd {
                        table = CouplingTable(harmonics, along, down, weight; a, b, c)
                        pair = Couple(x[:, :, a^2:(a + 1)^2], x[:, :, b^2:(b + 1)^2], table)
                        ways = Concat(ways, Unsqueeze(pair, axis=1), axis=1)
                    }
                }
            }
            yield ways
        }
        yield kinds
    }
    results = for o in 0:outputs + 1 {
        r = WeighPaths(Unsqueeze(x[:, :, o^2:(o + 1)^2], axis=1), atoms; elements)
        r = r + WeighPaths(pairs[o][0], atoms; elements)
        for c in 0:degree + outputs + 1 {
            for d in 0:degree + 1 {
                if o >= abs(c - d) && o <= c + d {
                    table = CouplingTable(harmonics, along, down, weight; a=c, b=d, c=o)
                    pair = WeighPaths(pairs[c][(c + d + o) % 2], atoms; elements)
                    r = r + Couple(pair, x[:, :, d^2:(d + 1)^2], table)
                }
            }
        }
        yield MixChannels(r, out=C)
    }
    y = Concat(results..., axis=2)
}

# --- energy ---

layer GraphOfNode(@dtype(:int64) nodes: [G]; size: int) -> (graph: [size]) {
    """The number of the graph of every node, for `G` graphs with `nodes` nodes that follow each other."""
    ends = CumSum(nodes, axis=0)
    graph = Sum(Where(Unsqueeze(arange(size), axis=1) .>= Unsqueeze(ends, axis=0), 1, 0), axes=1)
}

model MACE(@dtype(:int64) atoms: [V], positions: [V, 3], @dtype(:int64) src: [E], @dtype(:int64) dst: [E],
           shift: [E, 3], @dtype(:int64) nodes: [G];
           elements: int = 3, dim: int = 256, equivariance: int = 2, degree: int = 3, layers: int = 2,
           basis: int = 8, cutoff: float = 5.0, neighbors: float = 1.0) -> (energy: [G]) {
    """
    Energy of molecules or crystals. `atoms` numbers the chemical elements the model knows, `src` and `dst`
    list all ordered pairs of atoms closer than the cutoff, `shift` is the offset of the target in a periodic cell (else 0),
    `nodes` counts the atoms of each structure. The defaults are the model of the paper for acetylacetone. `neighbors` is the mean
    number of neighbors in the training data.
    """
    state element_energy: [elements]
    """Energy of the isolated atoms or the mean per atom."""
    state scale: [1]
    state offset: [1]
    vector = Gather(positions, dst) - Gather(positions, src) + shift
    distance = sqrt(Sum(vector .* vector, axes=1))
    radial = RadialBasis(distance; basis, cutoff)
    angular = SphericalHarmonics(vector ./ Unsqueeze(distance, axis=1); degree)
    (harmonics, along, down, weight) = SphereGrid(; degree=degree + equivariance)()
    h = Unsqueeze(Embedding(atoms; num=elements, dim) / sqrt(elements), axis=2)
    site = zeros([V, 1])
    for i in 0:layers {
        let inputs = ifelse(i == 0, 0, equivariance)
        let outputs = ifelse(i == layers - 1, 0, equivariance)
        (a, residual) = Interaction(h, atoms, src, dst, radial, angular, harmonics, along, down, weight;
                                    inputs, outputs, degree, elements, neighbors)
        h = SymmetricContraction(a, atoms, harmonics, along, down, weight; degree, outputs, elements) + residual
        if i < layers - 1 {
            site = site + Mix(h[:, :, 0], out=1)
        } else {
            site = site + Mix(NormalizedSiLU(Mix(h[:, :, 0], out=16)), out=1)
        }
    }
    atom = Gather(element_energy, atoms) + scale .* site[:, 0] + offset
    energy = SegmentReduce(atom, GraphOfNode(nodes; size=V); size=G)
}
```

- **Fidelity:** faithful to `mace-torch`, from elements and positions to the energy, for molecules
  and crystals, any `L` up to 2 and any degree of the harmonics up to 3. `element_energy`, `scale`
  and `offset` come from the training data. Left out: training, the search for neighbors, the
  forces, since SiNND has no derivatives, and the transformed distances and repulsion of later
  models.
- **Checked:** with the released weights of MACE-MP-0 small, medium and large against `mace-torch`
  0.3.17: total energies of water, ethanol, benzene, sodium chloride, silicon and iron agree within
  8e-6 eV at values up to -76 eV. With random weights, 32 channels and `L` = 0, 1 and 2 results
  agree within 1.4e-6.
- **Clebsch-Gordan coefficients:** the official code reads them from tables. The block computes
  them, since the coefficients for real harmonics are integrals of three harmonics over the sphere,
  up to a factor. The integrals are sums over 33 points without error. If `a + b + c` is odd, the
  integral vanishes, and slopes of the harmonics take the place of two factors.
- **Order of products:** the official code multiplies the full tables with the weights first. The
  block sums over the pairs with their weights before the third factor, with the same result.
- **Paper and code:** the parameters in Table 3 of the paper fit the code with 3 elements and
  `RealAgnosticResidualInteractionBlock` in both layers, as in MACE-MP-0.
- **Released weights:** the weights of the products for three factors have to be split by the degree
  of the pair and the third factor, those of the radial network by coupling.
- **Parameters:** 2,803,984 as in Table 3 of the paper; 1,376,272 with `equivariance=0`.
- **Std ops:** `ones`, `zeros`, `sqrt`, `Stack`, `Concat`, `const`, `arange`, `Unsqueeze`, `sin`,
  `cos`, `Expand`, `Reshape`, `abs`, `Rearrange`, `Sum`, `Linear`, `Gather`, `SiLU`, `Where`, `Pad`,
  `SegmentReduce`, `CumSum`, `Embedding`.
- **Local layers:** `SphericalHarmonics`, `SphereGrid`, `CouplingTable`, `Couple`, `Mix`,
  `MixChannels`, `MixByElement`, `NormalizedSiLU`, `RadialBasis`, `Interaction`, `WeighPaths`,
  `SymmetricContraction`, `GraphOfNode`.
- **ONNX:** exports with `sinnd-onnx`, 5,357 nodes, most of them for the coefficients. Run the
  export with one thread in onnxruntime, which adds up messages wrongly on several.

## References

- **Paper:** Ilyes Batatia, Dávid Péter Kovács, Gregor N. C. Simm, Christoph Ortner, Gábor Csányi,
  "MACE: Higher Order Equivariant Message Passing Neural Networks for Fast and Accurate Force
  Fields", NeurIPS 2022. <https://arxiv.org/abs/2206.07697>
- **Code:** <https://github.com/ACEsuit/mace>
- **Reference implementation:** pre-trained models, <https://github.com/ACEsuit/mace-foundations>
- **Further reading:** Ilyes Batatia et al., "A foundation model for atomistic materials chemistry",
  2023, <https://arxiv.org/abs/2401.00096>; Simon Batzner et al., "E(3)-Equivariant Graph Neural
  Networks for Data-Efficient and Accurate Interatomic Potentials", Nature Communications 13, 2022,
  <https://arxiv.org/abs/2101.03164>; Ilyes Batatia et al., "The Design Space of E(3)-Equivariant
  Atom-Centered Interatomic Potentials", 2022, <https://arxiv.org/abs/2205.06643>; Dávid Péter
  Kovács et al., "MACE-OFF: Transferable Short Range Machine Learning Force Fields for Organic
  Molecules", 2023, <https://arxiv.org/abs/2312.15211>; Mario Geiger, Tess Smidt, "e3nn: Euclidean
  Neural Networks", 2022, <https://arxiv.org/abs/2207.09453>
