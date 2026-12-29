---
name: GraphCast
aliases: [GraphCast_small, GraphCast_operational]
authors: [Remi Lam, Alvaro Sanchez-Gonzalez, Matthew Willson, Peter Wirnsberger, Meire Fortunato, et al.]
organization: [Google DeepMind]
published: 2022-12-24
venue: Science 2023
field: science
tags: [weather-forecasting, graph-neural-network, message-passing, icosahedral-mesh, multi-mesh, encoder-processor-decoder, autoregressive, era5, scientific-machine-learning]
parameters:
  GraphCast (0.25°, 37 levels): 36.5M
  GraphCast_small (1°, 13 levels): 36.0M
license: Apache-2.0 (code), CC BY 4.0 (weights)
sinnd: faithful
---

# GraphCast

GraphCast is a graph neural network that forecasts global weather at 0.25° resolution for 10 days
from two recent ERA5 states, in under a minute on a single TPU v4. It maps the latitude-longitude
grid onto a multiscale icosahedral mesh with an encoder-processor-decoder architecture and
outperforms ECMWF's operational deterministic forecast (HRES) on 90.3% of 1,380 targets.

## Purpose and applications

Numerical weather prediction solves the atmosphere's differential equations on supercomputers:
ECMWF's HRES produces a 10-day global forecast at 0.1° in about an hour on a 11,664-core cluster.
Machine-learning weather prediction instead fits a model directly to historical reanalysis data.
GraphCast was built to reach operational medium-range skill with one fast forward pass per 6-hour
step, predicting hundreds of surface and atmospheric variables at 0.25° (721 x 1,440 grid points,
about 28 km at the equator) and 37 pressure levels. It is used for deterministic global weather
forecasting, tropical-cyclone track prediction, atmospheric-river and extreme-temperature
prediction, and as a strong baseline and backbone for later probabilistic weather models such as
GenCast. Its weights and code were released for research and, since August 2026, commercial use.

## Key innovations

- **Multi-mesh graph on the sphere:** an icosahedron is midpoint-refined six times, and the edges of
  all refinement levels M0 to M6 are merged into one graph on the 40,962 finest-mesh nodes (327,660
  directed edges). Coarse edges act as long-range hubs, so 16 local message-passing steps propagate
  information across the globe without the quadratic cost of global attention or the polar
  distortion of a latitude-longitude grid.
- **Encoder-processor-decoder GNN over three typed graphs:** a Grid2Mesh GNN embeds the
  latitude-longitude grid onto the mesh, a 16-layer unshared mesh GNN processes the multi-mesh, and
  a Mesh2Grid GNN decodes the mesh back to the grid and predicts a residual state update. The
  encoder and decoder use position-dependent spatial features rather than raw coordinates.
- **Receiver-local spherical edge features:** every edge carries its normalized length and the 3-D
  difference between sender and receiver in the receiver's local coordinate frame (rotated to zero
  longitude and latitude). The same relative feature format serves mesh edges, Grid2Mesh
  radius-query edges and Mesh2Grid triangle-containment edges.
- **Autoregressive training and rollout:** the model predicts one 6-hour step as
  `X_{t+1} = X_t + delta` and is trained by backpropagation through 12 autoregressive steps (3
  days), then rolled out to 10 days (40 steps) at inference.
- **Operational medium-range skill with 36.7M parameters:** a relatively small model trained only on
  ERA5 beats HRES on 90.3% of 1,380 variable, level and lead-time targets, including improved
  tropical-cyclone tracks, atmospheric-river transport and extreme-heat prediction at longer leads.

## Architecture

Reference variant: GraphCast at 0.25° resolution, 37 pressure levels and multi-mesh M6, following
the released `GraphCast - ERA5 1979-2017 - resolution 0.25 - pressure levels 37 - mesh 2to6`
checkpoint (`latent_size = 512`, `gnn_msg_steps = 16`, `hidden_layers = 1`,
`radius_query_fraction_edge_length = 0.5999912857713345`; `GraphCast_small` stores exactly 0.6). A
single grid point is a vertical column of 5 surface variables (`2t`, `10u`, `10v`, `msl`, `tp`) and
6 atmospheric variables (`t`, `u`, `v`, `z`, `q`, `w`) at 37 pressure levels, 227 variables in
total. The grid has 721 x 1,440 = 1,038,240 nodes; the multi-mesh has 40,962 nodes; the Grid2Mesh
graph has 1,618,746 directed edges and the Mesh2Grid graph has 3,114,720 directed edges (3 mesh
nodes per grid point).

| Stage | Operation | Output shape |
|---|---|---|
| Input | two normalized weather states, 5 forcings at 3 times, 2 static fields, 3 spatial features | `[V_grid, 474]` |
| Mesh input | zero weather features plus 3 mesh spatial features | `[V_mesh, 3]` |
| Encoder Grid2Mesh | embed grid nodes, mesh nodes, grid-to-mesh edges to 512; one message-passing step | mesh `[V_mesh, 512]`, grid `[V_grid, 512]` |
| Processor ×16 | unshared mesh step: edge MLP `1536 -> 512 -> 512`, sum incoming edges, node MLP `1024 -> 512 -> 512`, residuals | mesh edges `[E_mesh, 512]`, mesh nodes `[V_mesh, 512]` |
| Decoder Mesh2Grid | embed mesh-to-grid edges to 512; one message-passing step; output MLP `512 -> 512 -> 227` | `[V_grid, 227]` |
| Output | add the predicted delta to the current state | next state `[V_grid, 227]` |

Every grid node feature vector concatenates the current and 6-hours-earlier states (2 × 227), the 5
forcing terms at `t-1`, `t` and `t+1` (total incident solar radiation, sine and cosine of day
progress, sine and cosine of year progress; 15 values), the two static fields (geopotential at the
surface and land-sea mask) and its spatial features `sin(latitude)` (the cosine of the colatitude
the code computes), `cos(longitude)` and `sin(longitude)`: 474 values, matching the paper's 5
constant plus 5 forcings at 3 steps plus 227 variables at 2 steps. Mesh nodes have the same 474-wide
encoder input with zeros in the 471 weather/forcing/static channels and their 3 spatial features.
Grid-to-mesh edges are added within `0.6` times the longest M6 edge (the paper's radius threshold);
mesh-to-grid edges connect every grid node to the three mesh nodes of the M6 triangle that contains
it. Edge features are the normalized edge distance and the 3-vector sender minus receiver position
in the receiver's local frame (4 values). Edge lengths are divided by the longest edge of each graph
(the checkpoint stores `0.6180338738074472` for mesh-to-grid edges).

All MLPs have one hidden layer of 512 units with swish (SiLU) activation; hidden and output widths
are 512, except the output MLP's 227 values. Encoder embeddings and all processor MLPs are followed
by LayerNorm (epsilon 1e-5, affine scale and offset), while the decoder output MLP has none.
Message-passing steps update edges with `[edge, sender node, receiver node]` through an MLP, sum the
updated incoming edges per receiver with `ScatterND(reduction=:add)`, and update nodes with
`[node, incoming sum]` through an MLP; every node and edge update adds its result to the previous
feature (residual). The Grid2Mesh step does not update grid nodes from incoming edges (grid nodes
send only); the processor has 16 unshared parameter sets; the decoder runs one message-passing step
and the output MLP on the grid nodes. The released full checkpoint holds 264 arrays with 36,464,582
values; 262 of them are the 36,348,131 parameters the current code builds, and the other two are an
orphan `decoder_nodes_mesh_nodes` output head (one 512 x 227 matrix and its 227 biases, 116,451
values) that the code no longer creates. The paper quotes 36.7 million.

## Features

- **Inputs:** two consecutive 6-hour ERA5 states on the 0.25° global grid (721 x 1,440), 5 forcing
  fields at three times, 2 static surface fields and node spatial features; all weather variables
  are normalized per variable and pressure level with ERA5 training statistics outside the model.
- **Outputs:** 227 weather variables per grid point (5 surface + 6 atmospheric variables × 37
  levels), returned as a normalized residual added to the current state; 10-day forecasts use
  autoregressive 6-hour steps (40 steps).
- **Resolution and graph:** fixed 0.25° grid and M6 multi-mesh for the reference checkpoint;
  `GraphCast_small` uses 1.0° and an M5 multi-mesh, and `GraphCast_operational` uses 13 pressure
  levels. The same GNN weights can operate on a different mesh size or resolution when the input and
  output widths match; only the graph connectivity and edge normalization are rebuilt.
- **Model size and inference:** 36.7M parameters (about 147 MB in float32); sparse message passing
  over 40,962 mesh nodes, 1.6M grid-to-mesh edges and 3.1M mesh-to-grid edges; one 10-day forecast
  takes under 60 seconds on one Cloud TPU v4; training uses bfloat16 activations and gradient
  checkpointing, evaluation uses float32.
- **Deterministic:** MSE training makes a single forecast approximate the conditional mean, so
  fine-scale features are blurred and extremes are smoothed; GenCast adds stochastic diffusion
  sampling and ensembles on top of the same encoder/decoder design.
- **Checkpoints and licensing:** official JAX/Haiku code and weights are Apache-2.0 (code) and CC BY
  4.0 (all other materials); since the update of 2026-08-06 the weights may also be used
  commercially. The repository provides the `GraphCast`, `GraphCast_small` and
  `GraphCast_operational` checkpoints and demo notebooks, now maintained as WeatherNext 1 Graph.

## Compute and data

- **Training data:** ECMWF ERA5 reanalysis from 1979 to 2017 (39 years) at 0.25° resolution, 37
  pressure levels, subsampled to 6-hour intervals. Training uses 1979–2015, validation 2016–2017 and
  test years 2018–2021 with causal splits; total precipitation is accumulated over the 6 hours
  before each time step. Targets are weighted mean squared errors with latitude-area weights,
  per-variable inverse-variance scaling of time differences and loss weights per pressure level
  (proportional to pressure, normalized to mean 1; 2t weight 1.0, 10u, 10v, msl and tp weight 0.1,
  six atmospheric variables weight 1.0, sum 7.4).
- **Training cost:** about four weeks on 32 Cloud TPU v4 devices with batch parallelism (batch size
  32, one example per device), bfloat16 activations and gradient checkpointing; AdamW with
  `beta1 = 0.9`, `beta2 = 0.95`, weight decay 0.1, gradient-norm clip 32. A three-phase curriculum
  trained 1,000 updates with the learning rate rising linearly to 1e-3 and 299,000 updates with a
  half-cosine decay back to 0, both with one autoregressive step, then 11,000 updates at a fixed
  learning rate of 3e-7 with the rollout growing from 2 to 12 steps, one more every 1,000 updates.
- **Results:** GraphCast outperforms HRES on 90.3% of 1,380 RMSE targets (significant at `p <= 0.05`
  on 89.9%) over 10-day forecasts; it improves tropical-cyclone track error and atmospheric-river
  IVT (by 25% at short leads and 10% at longer leads), and extreme-heat precision-recall at 5 and 10
  days is better than HRES, while HRES remains better for 12-hour 2t and at some upper levels. A
  10-day 0.25° forecast runs in under 60 seconds on one TPU v4.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| GraphCast (reference) | 2022 | 0.25°, 37 pressure levels, 721 x 1,440 grid, M6 multi-mesh with 40,962 nodes, 16 unshared GNN processor steps, 227 outputs per grid node | — |
| GraphCast_small | 2022 | 1.0° resolution, 13 pressure levels, M5 multi-mesh (10,242 nodes), trained on ERA5 1979–2015; 83 outputs and 186 input features per grid node, 35,979,347 parameters in 262 arrays, for low-memory inference | — |
| GraphCast_operational | 2023 | 0.25°, 13 pressure levels, pre-trained on ERA5 1979–2017 and fine-tuned on HRES 2016–2021; initializes from HRES inputs and predicts precipitation without precipitation input, so 184 input features; 36,019,878 values including the same orphan head | — |
| Pangu-Weather | 2022 | 3D Earth-specific transformer on a 0.25° grid, 13 pressure levels and 6-hour steps, trained on ERA5; the ML baseline of the paper, which GraphCast beats on 250 of the 252 published targets | [Pangu-Weather](pangu-weather.md) |
| GenCast | 2023 | diffusion-based ensemble successor: keeps the GraphCast encoder/decoder, replaces the processor with 16 standard transformer blocks (feature width 512, 4 heads) over a 6-refined icosahedral mesh (41,162 nodes, 246,960 edges) with 32-hop neighborhood attention; every LayerNorm becomes a conditional LayerNorm driven by a 16-dimensional noise-level encoding (32 Fourier frequencies, base period 16, through a 2-layer MLP); 20-step DPMSolver++2S sampler, 12-hour steps, 15-day 50-member ensembles at 0.25° and 13 levels; beats ENS on 97.4% of 1,320 targets | — |
| GraphCast retrained variants | 2023 | Four variants trained on ERA5 from 1979 up to 2017, 2018, 2019 and 2020 for evaluation in 2018–2021; recent data improves skill in later years | — |

## Lineage

- **Predecessors:** [message passing neural networks](mpnn.md) and graph-based learned simulators
  (MeshGraphNets, Pfaff et al., 2020; notably Keisler, 2022, "Forecasting Global Weather with Graph
  Neural Networks", arXiv:2202.07575), which inspired the encode-process-decode design and
  autoregressive GNN training; FourCastNet (2022) and Pangu-Weather (2022), earlier data-driven
  medium-range weather models at 0.25° based on Fourier neural operators and 3-D transformers,
  respectively ([Fourier neural operator](fourier-neural-operator.md) covers AFNO and FourCastNet);
  the ERA5 reanalysis and WeatherBench benchmark.
- **Successors:** GenCast (2023, arXiv:2312.15796), which replaces the GNN processor by a graph
  transformer and predicts conditional distributions with diffusion for ensembles; GraphCast is part
  of Google DeepMind's WeatherNext family (WeatherNext 1 Graph and WeatherNext 1 Gen), with later
  WeatherNext models extending the line.

## Strengths and weaknesses

### Strengths

- High operational skill with a small 36.7M-parameter model: beats HRES on 90.3% of 1,380 targets
  and runs a 10-day 0.25° forecast in under a minute on one TPU v4.
- Multi-mesh message passing gives global, multiscale information flow in 16 steps without quadratic
  attention and handles arbitrary mesh-like discretizations; the grid encoder and decoder are simple
  1-layer GNNs on sparse edges.
- Local receiver-coordinate edge features encode spherical geometry and relative direction without
  global rotation augmentation; all spatial features are analytic.
- Trained only on ERA5 reanalysis with a weighted autoregressive MSE objective; no hand-designed
  physics solver and no simulated forecast data are needed.

### Weaknesses

- Deterministic MSE training yields blurry forecast samples and under-dispersed extremes; it does
  not model uncertainty, and a 50-member ensemble must come from perturbing initial states or from a
  different model such as GenCast.
- Fixed 0.25° latitude-longitude grid, 37 pressure levels and 6-hour steps: the three graphs contain
  over 1M grid nodes and 4.7M directed edges, so memory and compute are high, and changing
  resolution or levels requires a new graph and checkpoint width.
- HRES remains better on some targets (12-hour 2t, some short leads and stratospheric levels; levels
  at or below 50 hPa carry only 0.66% of the loss weight), and precipitation is left out of the main
  evaluation because of ERA5 biases.
- Training is expensive (four weeks on 32 TPU v4 devices with backpropagation through 12
  autoregressive steps); input preprocessing (normalization, forcing terms, graph construction and
  local-coordinate rotations) runs outside the network and must match the checkpoint.

## SiNND

```sinnd
import std.nn

layer SwishMLP(x: [B..., I]; out: int, hidden: int = 512) -> (y: [B..., out]) {
    """
    MLP with one swish hidden layer followed by a LayerNorm, the MLP of the encoder and
    processor of DeepTypedGraphNet (`hidden_layers = 1`).
    """
    y = LayerNorm(Linear(SiLU(Linear(x; out=hidden)); out))
}

layer OutputMLP(x: [B..., I]; out: int, hidden: int = 512) -> (y: [B..., out]) {
    """Decoder output MLP: one swish hidden layer and no LayerNorm."""
    y = Linear(SiLU(Linear(x; out=hidden)); out)
}

layer Grid2Mesh(x_grid: [V_grid, in_features], x_mesh: [V_mesh, 3], g2m_edge: [E_g2m, 4],
                @dtype(:int64) g2m_src: [E_g2m], @dtype(:int64) g2m_dst: [E_g2m];
                in_features: int = 474, latent: int = 512)
    -> (mesh_out: [V_mesh, latent], grid_out: [V_grid, latent]) {
    """
    Encoder of Sec. 3.4: embed the grid nodes, mesh nodes and grid-to-mesh edges to `latent`
    features, then run one message passing step on the Grid2Mesh graph with residuals. Mesh
    nodes have zero input features for the weather channels and only their 3 spatial features.
    """
    assert in_features >= 3, "`in_features` must include the 3 spatial features"
    grid = SwishMLP(x_grid; out=latent, hidden=latent)
    mesh = SwishMLP(Concat(zeros([V_mesh, in_features - 3]), x_mesh, axis=-1);
                    out=latent, hidden=latent)
    edge = SwishMLP(g2m_edge; out=latent, hidden=latent)
    edge = edge + SwishMLP(Concat(edge, Gather(grid, g2m_src), Gather(mesh, g2m_dst), axis=-1);
                           out=latent, hidden=latent)
    received = SegmentReduce(edge, g2m_dst; size=V_mesh)
    mesh = mesh + SwishMLP(Concat(mesh, received, axis=-1); out=latent, hidden=latent)
    # Grid nodes only send, so their update reads the node features alone.
    grid = grid + SwishMLP(grid; out=latent, hidden=latent)
    mesh_out = mesh
    grid_out = grid
}

layer MeshBlock(node: [V_mesh, latent], edge: [E_mesh, latent],
                @dtype(:int64) mesh_src: [E_mesh], @dtype(:int64) mesh_dst: [E_mesh];
                latent: int = 512)
    -> (node_out: [V_mesh, latent], edge_out: [E_mesh, latent]) {
    """
    One unshared processor step of Sec. 3.5 on the multi-mesh: update every mesh edge from its
    feature and the sender and receiver node features, aggregate the updated incoming edges per
    receiver and update the nodes, both with residual connections.
    """
    edge = edge + SwishMLP(Concat(edge, Gather(node, mesh_src), Gather(node, mesh_dst), axis=-1);
                           out=latent, hidden=latent)
    received = SegmentReduce(edge, mesh_dst; size=V_mesh)
    node = node + SwishMLP(Concat(node, received, axis=-1); out=latent, hidden=latent)
    node_out = node
    edge_out = edge
}

layer Mesh2Grid(mesh: [V_mesh, latent], grid: [V_grid, latent], m2g_edge: [E_m2g, 4],
                @dtype(:int64) m2g_src: [E_m2g], @dtype(:int64) m2g_dst: [E_m2g];
                latent: int = 512, out: int = 227) -> (y: [V_grid, out]) {
    """
    Decoder of Sec. 3.6: embed the mesh-to-grid edges, run one message passing step on the
    Mesh2Grid graph (edge update from mesh sender and grid receiver, then grid node update with
    the aggregated edges), both with residuals, and apply the output MLP to every grid node.
    """
    edge = SwishMLP(m2g_edge; out=latent, hidden=latent)
    edge = edge + SwishMLP(Concat(edge, Gather(mesh, m2g_src), Gather(grid, m2g_dst), axis=-1);
                           out=latent, hidden=latent)
    received = SegmentReduce(edge, m2g_dst; size=V_grid)
    grid = grid + SwishMLP(Concat(grid, received, axis=-1); out=latent, hidden=latent)
    # The step also updates the mesh nodes, which only send here and which no later layer reads;
    # the released checkpoint holds its weights.
    mesh = mesh + SwishMLP(mesh; out=latent, hidden=latent)
    y = OutputMLP(grid; out, hidden=latent)
}

model GraphCast(grid: [V_grid, in_features], mesh_spatial: [V_mesh, 3], g2m_edge: [E_g2m, 4],
                @dtype(:int64) g2m_src: [E_g2m], @dtype(:int64) g2m_dst: [E_g2m],
                mesh_edge: [E_mesh, 4],
                @dtype(:int64) mesh_src: [E_mesh], @dtype(:int64) mesh_dst: [E_mesh],
                m2g_edge: [E_m2g, 4],
                @dtype(:int64) m2g_src: [E_m2g], @dtype(:int64) m2g_dst: [E_m2g];
                in_features: int = 474, out: int = 227, latent: int = 512,
                steps: int = 16) -> (delta: [V_grid, out]) {
    """
    Reference GraphCast (0.25 degree, 37 pressure levels, multi-mesh M6): two normalized weather
    states, forcings and static features on the 721 x 1,440 grid are encoded onto the 40,962-node
    multi-mesh, processed by 16 message passing steps and decoded back to the 227 variables per
    grid node. `grid` holds the 474 input features per grid node, `mesh_spatial` the
    sin(latitude), cos(longitude), sin(longitude) features, and every edge list its normalized
    length and its 3 relative-position features. The returned `delta` is added to the current
    state to get the next state (Eq. 18).
    """
    (mesh, grid_latent) = Grid2Mesh(grid, mesh_spatial, g2m_edge, g2m_src, g2m_dst;
                                    in_features, latent)
    edge = SwishMLP(mesh_edge; out=latent, hidden=latent)
    for step in 0:steps {
        (mesh, edge) = MeshBlock(mesh, edge, mesh_src, mesh_dst; latent)
    }
    delta = Mesh2Grid(mesh, grid_latent, m2g_edge, m2g_src, m2g_dst; latent, out)
}
```

- **Fidelity:** faithful: reference 0.25° GraphCast with 37 pressure levels, 474 grid features, 227
  outputs per grid node, `latent_size = 512`, 16 unshared processor steps, one hidden layer with
  swish (SiLU) and LayerNorm (except the decoder output MLP), residuals on node and edge updates,
  zero weather channels in the mesh-node encoder input and 3 mesh spatial features per mesh node.
  The block takes the three typed graphs (multi-mesh M6, Grid2Mesh, Mesh2Grid) as node, edge and
  index inputs; building the icosahedral mesh, radius and triangle containment queries,
  receiver-local relative edge features, ERA5 normalization, forcing terms and output
  de-normalization stay outside the network. `Grid2Mesh` has `f32_aggregation = true` in the
  official code (a precision detail, left out). The decoder's update of the mesh nodes is kept
  although nothing reads it, because the released checkpoint holds its weights. The returned delta
  is added to the current state (`X_{t+1} = X_t + delta`, Eq. 18). The block has 36,348,131
  parameters, which is what the current official code builds; the paper quotes 36.7 million.
- **Std ops:** `Linear`, `SiLU`, `LayerNorm`, `SegmentReduce`, `Concat`, `Gather`, `zeros`, `+`.
- **Local layers:** `SwishMLP` (swish MLP with LayerNorm), `OutputMLP` (decoder output MLP without
  LayerNorm), `Grid2Mesh`, `MeshBlock` (one unshared processor step) and `Mesh2Grid`.
- **ONNX:** exports with `sinnd-onnx` at the default opset 23 / IR 11: 262 initializers, 484 nodes,
  36,348,131 parameters (about 145 MB with zero weights), 11 inputs (`grid [V_grid, 474]`,
  `mesh_spatial [V_mesh, 3]`, `g2m_edge [E_g2m, 4]`, `g2m_src`, `g2m_dst`, `mesh_edge [E_mesh, 4]`,
  `mesh_src`, `mesh_dst`, `m2g_edge [E_m2g, 4]`, `m2g_src`, `m2g_dst`) and output
  `delta [V_grid, 227]`. Ops: `Add` 126, `MatMul` 88, `Sigmoid` 44, `Mul` 44, `LayerNormalization`
  43, `Concat` 40, `Gather` 38, `ConstantOfShape` 19, `Unsqueeze` 18, `ScatterND` 18 (the segment
  sums), `Constant` 4, `Shape` 2. `onnx.checker` accepts the export and onnxruntime runs it.
- **Numeric check:** all 262 tensors of the released 0.25° / 37-level checkpoint map one to one onto
  the export's initializers with equal shapes (36,348,131 of its 36,464,582 values; the rest is the
  orphan head). Filled with them, the export agrees with an own NumPy transcription of the official
  JAX forward pass on a small synthetic graph (5 grid nodes, 4 mesh nodes, 7 Grid2Mesh, 12 mesh and
  9 Mesh2Grid edges, every node a receiver) to max absolute 8.1e-6 and mean 1.1e-6 on outputs
  between -9.8 and 16.8.

## References

- **Paper:** Remi Lam, Alvaro Sanchez-Gonzalez, Matthew Willson, Peter Wirnsberger, Meire Fortunato,
  et al., "Learning skillful medium-range global weather forecasting", Science 382, 1416–1421
  (2023), <https://doi.org/10.1126/science.adi2336>; preprint "GraphCast: Learning skillful
  medium-range global weather forecasting", arXiv:2212.12794 (2022-12-24),
  <https://arxiv.org/abs/2212.12794>
- **Code:** DeepMind GraphCast, <https://github.com/google-deepmind/graphcast>, moved to
  <https://github.com/google-deepmind/weathernext> as WeatherNext 1 Graph
  (`weathernext/weathernext1_graph/graphcast.py` and `weathernext/utils/legacy/`)
- **Reference implementation and weights:** official JAX/Haiku release in `graphcast/` of the
  DeepMind Cloud Storage bucket; Hugging Face mirrors
  <https://huggingface.co/shermansiu/dm_graphcast> (full 0.25° / 37-level checkpoint),
  <https://huggingface.co/shermansiu/dm_graphcast_small> and
  <https://huggingface.co/shermansiu/dm_graphcast_operational>
- **Further reading:** Ilan Price, Alvaro Sanchez-Gonzalez, Ferran Alet, et al., "GenCast:
  Diffusion-based ensemble forecasting for medium-range weather", arXiv:2312.15796 (2023),
  <https://arxiv.org/abs/2312.15796>; Kaifeng Bi et al., "Pangu-Weather: A 3D High-Resolution Model
  for Fast and Accurate Global Weather Forecast", arXiv:2211.02556 (2022),
  <https://arxiv.org/abs/2211.02556>; Jaideep Pathak et al., "FourCastNet: A Global Data-driven
  High-resolution Weather Model using Adaptive Fourier Neural Operators", arXiv:2202.11214 (2022),
  <https://arxiv.org/abs/2202.11214>; Ryan Keisler, "Forecasting Global Weather with Graph Neural
  Networks", arXiv:2202.07575 (2022), <https://arxiv.org/abs/2202.07575>
