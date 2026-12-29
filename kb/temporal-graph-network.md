---
name: Temporal Graph Networks
aliases: [TGN, TGN-attn]
authors: [Emanuele Rossi, Ben Chamberlain, Fabrizio Frasca, Davide Eynard, Federico Monti, et al.]
organization: [Twitter]
published: 2020-06-18
venue: ICML 2020 Workshop on Graph Representation Learning
field: graph
fields: [recommendation]
tags: [graph, dynamic-graph, memory, message-passing, attention, link-prediction, recurrent]
parameters:
  TGN-attn (links): 1.22M
  TGN-attn (nodes): 1.17M
license: Apache-2.0
sinnd: faithful
---

# Temporal Graph Networks

TGN learns from graphs that arrive as a stream of events, such as users who edit pages. Every node
has a memory that a recurrent cell updates with each event, and attention over the latest neighbors
turns the memories into predictions. Earlier models for such graphs are special cases.

## Purpose and applications

In social networks and shops, links appear at any time and new nodes join. Networks for static
graphs ignore the order, and models that work on snapshots miss what happens in between. TGN reads
the events themselves.

It predicts future links, for example what a user will click next, and classifies nodes at a point
in time, such as users about to be banned. PyTorch Geometric has a version of it, which is a common
starting point for work on temporal graphs.

## Key innovations

- **Modules for memory** (§3.1): message, aggregator, updater and embedding are separate parts.
  JODIE, DyRep and TGAT are obtained by choosing them (Table 1).
- **Memory and neighborhood together**: a memory gets stale when a node is inactive. The embedding
  reads the memories of the neighbors as well, which may be fresher.
- **Training through the memory** (§3.2): updating the memory with an event before predicting it
  would leak the answer. The messages are kept and applied at the start of the next batch, so the
  loss still reaches the modules of the memory.

## Architecture

Reference variant: TGN-attn as released, for `V` nodes, `E` events and a batch of `B` events. Each
event is scored together with a wrong destination.

| Stage | Operation | Output shape |
|---|---|---|
| State | memory and time of the last update of all nodes | `[V, 172]`, `[V]` |
| Neighbors | the last 10 events before the time of the batch, for sources, destinations and wrong destinations | `[3B, 10]` |
| Attention | 2 heads; query: node and time span 0; keys: neighbor, event, time since the event | `[3B, 344]` |
| Embedding | two dense layers over the result and the node itself | `[3B, 172]` |
| Score | two dense layers over a pair, sigmoid | 2 times `[B]` |
| Messages | both memories, features of the event, time since the last update | `[2B, 688]` |
| Memory | last message per node, GRU | `[V, 172]` |

A node enters the attention as the sum of its memory and its features. Time spans are encoded by
cosines with learned frequencies, the same ones everywhere.

The memory a batch reads contains all earlier batches but none of its own events; earlier events of
the batch show up as neighbors only. The result does not depend on whether the messages are applied
at the end of a batch, as here, or at the start of the next one, as in training.

## Features

- **Input:** a list of events with time and features, and features of the nodes if there are any. In
  the public data sets the features of the nodes are zeros.
- **Output:** the probability of a link, or a class for a node at a time.
- **New nodes:** they start with an empty memory; no weight belongs to a node.
- **Streaming:** the state between batches is one vector and one time per node.
- **Checkpoints:** none released.

## Compute and data

- **Data:** Wikipedia (9,227 nodes, 157,474 edits), Reddit (11,000 nodes, 672,447 posts) and Twitter
  (8,861 nodes, 119,872 retweets), split 70/15/15 by time. The first two have 172 features per
  event, computed from the text.
- **Training:** Adam with a learning rate of 1e-4, batches of 200 events and one wrong destination
  per event; it stops after 5 epochs without progress. Mean of 10 runs.
- **Future links**, average precision for known / new nodes: 98.46 / 97.81% on Wikipedia, 98.70 /
  97.55% on Reddit, 94.52 / 91.37% on Twitter. TGAT has 95.34 / 93.99%, 98.12 / 96.62% and 70.02 /
  66.35%.
- **Classes of nodes**, area under the ROC curve: 87.81% on Wikipedia and 67.06% on Reddit; TGAT has
  83.69 and 65.56%.
- **Speed:** up to 30 times faster per epoch than TGAT, since one layer is enough.
- **Parts:** without the memory the precision falls by nearly 4 points. A second layer brings no
  gain. The mean of the messages is slightly better than the last one but more than 3 times slower.

## Common deviations

| Variant | Year | Change | Sheet |
|---|:--:|---|---|
| JODIE | 2019 | no neighbors; the memory is scaled by the time since its update, vanilla RNN; `embedding=:time, cell=:rnn` | — |
| DyRep | 2019 | vanilla RNN, the memory is the embedding; attention over the neighbors of the destination goes into the message | — |
| TGAT | 2020 | no memory, two layers of attention with 20 neighbors | — |
| TGN-2l | 2020 | two layers; the neighbors read 10 neighbors of their own; `layers=2` | — |
| TGN-sum | 2020 | a sum instead of attention; `embedding=:sum` | — |
| TGN-id, TGN-time | 2020 | no neighbors, only the memory; `embedding=:identity` or `:time` | — |
| TGN-mean | 2020 | mean of all messages of a batch; `aggregator=:mean` | — |
| TGN-no-mem | 2020 | no memory: the block with zeros as memory in every batch | — |

## Lineage

- **Predecessors:** JODIE, DyRep, TGAT, [GAT](gat.md), [GraphSAGE](graphsage.md),
  [Message Passing Neural Network](mpnn.md), [GRU](gru.md).
- **Successors:** `TGNMemory` in PyTorch Geometric.

## Strengths and weaknesses

### Strengths

- Uses the exact time and order of events.
- The memory keeps what happened long ago, so one layer and 10 neighbors are enough.
- The parts can be exchanged, which makes earlier models comparable.
- Works for nodes not seen in training.

### Weaknesses

- The memory knows nothing of the other events in the same batch, so large batches work with an
  outdated one; the authors settle on 200.
- Events must be processed in order, so an epoch cannot be shuffled.
- The memory grows with the number of nodes; the released code keeps it as a dense matrix.
- The gain over [GraphSAGE](graphsage.md) is small on Reddit: 98.70 against 97.65%.

## SiNND

```sinnd
import std.nn

layer TimeEncoding(t: [S...]; dim: int) -> (y: [S..., dim]) {
    """Cosines of a time span with learned frequencies and phases (TGAT). They start at `10^(-9 i / (dim - 1))` and 0."""
    param frequency: [dim]
    param phase: [dim]
    y = cos(Unsqueeze(t, axis=-1) .* frequency .+ phase)
}

layer RecentEvents(@dtype(:int64) node: [Q], time: [Q], @dtype(:int64) source: [E], @dtype(:int64) destination: [E],
                   when: [E]; count: int) -> (events: [Q, count], near: [Q, count]) {
    """
    The last `count` events of every node before a time, and the other node of each. Events are numbered by time;
    event 0 and node 0 fill up what is missing.
    """
    is_source = Unsqueeze(node, axis=1) .== source
    takes_part = is_source .| (Unsqueeze(node, axis=1) .== destination)
    (events, _) = TopK(Where(takes_part .& (when .< Unsqueeze(time, axis=1)), arange(E), 0), k=count)
    sources = Gather(source, events)
    near = Where(sources .== Unsqueeze(node, axis=1), Gather(destination, events), sources)
}

layer Merge(a: [N, A], b: [N, B]; hidden: int, out: int) -> (y: [N, out]) {
    """Two dense layers over a pair of vectors."""
    y = Linear(ReLU(Linear(Concat(a, b, axis=1), out=hidden)); out)
}

layer TemporalAttention(h: [Q, D], neighbors: [Q, K, D], features: [Q, K, F], ago: [Q, K],
                        @dtype(:int64) near: [Q, K]; encode: layer, heads: int = 2) -> (y: [Q, D]) {
    """
    Temporal graph attention (Eq. 5 to 9): a node asks its recent neighbors with its features and the time span 0; keys and
    values hold their features, those of the events and how long ago they were. A node without events gets zeros.
    """
    let dim = 2D
    query = Linear(Concat(h, encode(zeros([Q])), axis=1), out=dim)
    context = Concat(neighbors, features, encode(ago), axis=2)
    known = near .!= 0
    lonely = !Any(known, axes=1, keepdims=true)
    mask = Where(Unsqueeze(Unsqueeze(known .| lonely, axis=1), axis=1), 0.0, -inf)
    read = ScaledDotProductAttention(Unsqueeze(query, axis=1), Linear(context, out=dim), Linear(context, out=dim),
                                     mask; heads)
    y = Merge(Where(lonely, 0.0, Linear(read[:, 0, :], out=dim)), h; hidden=D, out=D)
}

layer TemporalSum(h: [Q, D], neighbors: [Q, K, D], features: [Q, K, F], ago: [Q, K]; encode: layer) -> (y: [Q, D]) {
    """The cheaper alternative (Eq. 10 and 11): one dense layer and a sum over the neighbors."""
    summed = ReLU(Sum(Linear(Concat(neighbors, encode(ago), features, axis=2), out=D), axes=1))
    y = Linear(Concat(summed, h, encode(zeros([Q])), axis=1), out=D)
}

layer GraphEmbedding(@dtype(:int64) node: [Q], time: [Q], x: [V, D], memory: [V, D], @dtype(:int64) source: [E],
                     @dtype(:int64) destination: [E], when: [E], features: [E, F];
                     kind: enum(:attention, :sum), encode: layer, layers: int, count: int, heads: int)
    -> (z: [Q, D]) {
    """
    Embeds nodes at a time from memory and features of their neighborhood. With several layers the neighbors are embedded first, at the
    same time, from their own neighbors: the sets of nodes are collected from the outside in.
    """
    (events, nears, times) = for i in 0:layers {
        (event, near) = RecentEvents(node, time, source, destination, when; count)
        now = time
        node = Concat(node, Reshape(near, shape=[_]), axis=0)
        time = Concat(time, Reshape(Expand(Unsqueeze(time, axis=1), shape=[size(near, 0), count]), shape=[_]), axis=0)
        yield (event, near, now)
    }
    h = Gather(memory + x, node)
    for i in 0:layers {
        let hop = layers - 1 - i
        let N = size(nears[hop], 0)
        ago = Unsqueeze(times[hop], axis=1) .- Gather(when, events[hop])
        neighbors = Reshape(h[N:end], shape=[N, count, D])
        edge = Gather(features, events[hop])
        if kind == :attention {
            h = TemporalAttention(h[0:N], neighbors, edge, ago, nears[hop]; encode, heads)
        } else {
            h = TemporalSum(h[0:N], neighbors, edge, ago; encode)
        }
    }
    z = h
}

layer UpdateMemory(memory: [V, D], updated: [V], @dtype(:int64) source: [B], @dtype(:int64) destination: [B],
                   time: [B], features: [B, F];
                   encode: layer, aggregator: enum(:last, :mean), message_dim: int, cell: enum(:gru, :rnn))
    -> (memory_new: [V, D], updated_new: [V]) {
    """
    Every event sends a message to both of its nodes: both memories, the features and the time since the last update of the
    receiver (Eq. 1). A node keeps the last message or the mean of its messages, optionally passed through an MLP, and a recurrent
    cell writes it into the memory (Eq. 3 and 4).
    """
    who = Concat(source, destination, axis=0)
    other = Concat(destination, source, axis=0)
    times = Concat(time, time, axis=0)
    raw = Concat(Gather(memory, who), Gather(memory, other), Concat(features, features, axis=0),
                 encode(times - Gather(updated, who)), axis=1)
    order = SegmentReduce(arange(2B, step=1.0) + 1.0, who; size=V, reduction=:max)
    has_news = order .> 0.0
    last = round(max(order - 1.0, 0.0))
    if aggregator == :last {
        message = Gather(raw, last)
    } else {
        message = SegmentReduce(raw, who; size=V, reduction=:mean)
    }
    if message_dim > 0 {
        message = Linear(ReLU(Linear(message, out=(2D + F + D) ÷ 2)), out=message_dim)
    }
    if cell == :gru {
        written = GRUCell(message, memory; hidden=D)
    } else {
        written = RNNCell(message, memory; hidden=D)
    }
    memory_new = Where(Unsqueeze(has_news, axis=1), written, memory)
    updated_new = Where(has_news, Gather(times, last), updated)
}

layer Embed(memory: [V, D], updated: [V], x: [V, D], @dtype(:int64) source: [E], @dtype(:int64) destination: [E],
            when: [E], features: [E, F], @dtype(:int64) node: [Q], time: [Q], @dtype(:int64) role: [Q];
            encode: layer, embedding: enum(:attention, :sum, :time, :identity), layers: int, count: int, heads: int)
    -> (z: [Q, D]) {
    """One of the embedding modules; `:time` is that of JODIE, which moves the memory by the time since its last update."""
    if embedding == :identity {
        z = Gather(memory, node)
    } else if embedding == :time {
        state mean: [2]
        state deviation: [2]
        """Statistics of the time between events of sources and of destinations."""
        span = (time - Gather(updated, node) - Gather(mean, role)) ./ Gather(deviation, role)
        z = Gather(memory, node) .* (1.0 + Linear(Unsqueeze(span, axis=1), out=D))
    } else {
        z = GraphEmbedding(node, time, x, memory, source, destination, when, features;
                           kind=embedding, encode, layers, count, heads)
    }
}

model TemporalGraphNetwork(memory: [V, dim], updated: [V], x: [V, dim], @dtype(:int64) source: [E],
                           @dtype(:int64) destination: [E], when: [E], features: [E, F], @dtype(:int64) batch: [B],
                           @dtype(:int64) other: [B];
                           dim: int = 172, F: int = 172, embedding: enum(:attention, :sum, :time, :identity) = :attention,
                           aggregator: enum(:last, :mean) = :last, cell: enum(:gru, :rnn) = :gru, message_dim: int = 0,
                           layers: int = 1, neighbors: int = 10, heads: int = 2)
    -> (score: [B], score_other: [B], memory_new: [V, dim], updated_new: [V]) {
    """
    Predicts links between the nodes of a stream of events and updates the memory. All known events are listed by time: `source`, `destination`, `when` and
    `features`. `batch` numbers the events to score, `other` gives a wrong destination for each. The memory starts with
    zeros; the results of one batch are the inputs of the next. Node 0 and event 0 are padding with zeros.
    """
    let encode = TimeEncoding(; dim)
    from = Gather(source, batch)
    to = Gather(destination, batch)
    time = Gather(when, batch)
    role = min(FloorDiv(arange(3B), B), 1)
    z = Embed(memory, updated, x, source, destination, when, features, Concat(from, to, other, axis=0),
              Concat(time, time, time, axis=0), role; encode, embedding, layers, count=neighbors, heads)
    let decode = Merge(; hidden=dim, out=1)
    score = sigmoid(decode(z[0:B], z[B:2B])[:, 0])
    score_other = sigmoid(decode(z[0:B], z[2B:3B])[:, 0])
    (memory_new, updated_new) = UpdateMemory(memory, updated, from, to, time, Gather(features, batch);
                                             encode, aggregator, message_dim, cell)
}

model TemporalNodeClassifier(memory: [V, dim], updated: [V], x: [V, dim], @dtype(:int64) source: [E],
                             @dtype(:int64) destination: [E], when: [E], features: [E, F],
                             @dtype(:int64) batch: [B];
                             dim: int = 172, F: int = 172, neighbors: int = 10, heads: int = 2)
    -> (y: [B], memory_new: [V, dim], updated_new: [V]) {
    """
    Predicts whether the state of the source changes with an event, such as the ban of a user. The network is the one trained on links;
    only the three dense layers at the end learn from labels.
    """
    let encode = TimeEncoding(; dim)
    from = Gather(source, batch)
    time = Gather(when, batch)
    z = GraphEmbedding(from, time, x, memory, source, destination, when, features;
                       kind=:attention, encode, layers=1, count=neighbors, heads)
    h = Dropout(ReLU(Linear(z, out=80)), p=0.1)
    h = Dropout(ReLU(Linear(h, out=10)), p=0.1)
    y = sigmoid(Linear(h, out=1)[:, 0])
    (memory_new, updated_new) = UpdateMemory(memory, updated, from, Gather(destination, batch), time,
                                             Gather(features, batch);
                                             encode, aggregator=:last, message_dim=0, cell=:gru)
}
```

- **Fidelity:** faithful to the released code: `TemporalGraphNetwork` for links with its options for
  embedding, aggregator, message and cell, and `TemporalNodeClassifier`. The search for the last
  neighbors is part of the block. Left out: training, uniform sampling of neighbors, DyRep, and
  events that delete links or concern a single node, which are not in the code either.
- **Checked:** against a transcription of the official code with random weights, over a stream of 7
  batches with 50 events each, with the memory passed on. Scores agree within 1.2e-6, the memory
  within 1.6e-6 for TGN-attn, TGN-2l, TGN-sum, TGN-sum with two layers and mean, JODIE, TGN-id with
  an MLP for the messages, and the classifier.
- **Widths:** Table 5 of the paper gives 100 for nodes and times. The released code reads these
  options but takes the width of the features of the nodes, 172, for both.
- **Order of messages:** if a node is a source and a destination in the same batch, its last message
  is that of the destination, as in the released code.
- **Unused weights:** the released code creates a layer norm for the memory (344 weights) and never
  applies it; the block has none.
- **Parameters:** 1,216,385 for links and 1,171,533 for nodes. The memory is not counted.
- **Std ops:** `cos`, `Unsqueeze`, `TopK`, `Where`, `arange`, `Gather`, `Linear`, `ReLU`, `Concat`,
  `zeros`, `Any`, `ScaledDotProductAttention`, `Sum`, `Reshape`, `Expand`, `SegmentReduce`, `round`,
  `max`, `GRUCell`, `RNNCell`, `min`, `FloorDiv`, `sigmoid`, `Dropout`.
- **Local layers:** `TimeEncoding`, `RecentEvents`, `Merge`, `TemporalAttention`, `TemporalSum`,
  `GraphEmbedding`, `UpdateMemory`, `Embed`.
- **ONNX:** exports with `sinnd-onnx`, 187 nodes for `TemporalGraphNetwork` and 167 for
  `TemporalNodeClassifier`. Run the export with one thread in onnxruntime, which computes the last
  message per node wrongly on several. At least 10 events must be known.

## References

- **Paper:** Emanuele Rossi, Ben Chamberlain, Fabrizio Frasca, Davide Eynard, Federico Monti,
  Michael Bronstein, "Temporal Graph Networks for Deep Learning on Dynamic Graphs", ICML 2020
  Workshop on Graph Representation Learning. <https://arxiv.org/abs/2006.10637>
- **Code:** <https://github.com/twitter-research/tgn>
- **Reference implementation:** PyTorch Geometric `TGNMemory`,
  <https://github.com/pyg-team/pytorch_geometric>
- **Further reading:** Srijan Kumar, Xikun Zhang, Jure Leskovec, "Predicting Dynamic Embedding
  Trajectory in Temporal Interaction Networks", KDD 2019, <https://arxiv.org/abs/1908.01207>; Da Xu
  et al., "Inductive Representation Learning on Temporal Graphs", ICLR 2020,
  <https://arxiv.org/abs/2002.07962>
