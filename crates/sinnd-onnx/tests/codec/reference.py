"""Writes reference.onnx with the official onnx package (development only, not run by tests).

The model touches every message the codec models. Fields are set only to non-default values, so
the reference serializer and the codec of sinnd-onnx must produce identical bytes.

    python -I reference.py
"""

import os

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

then_graph = helper.make_graph(
    [helper.make_node("Identity", ["x"], ["then_y"], name="then/id")],
    "then_body",
    [],
    [helper.make_tensor_value_info("then_y", TensorProto.FLOAT, ["N", 4])],
)
else_graph = helper.make_graph(
    [helper.make_node("Neg", ["x"], ["else_y"], name="else/neg")],
    "else_body",
    [],
    [helper.make_tensor_value_info("else_y", TensorProto.FLOAT, ["N", 4])],
)

weight = numpy_helper.from_array(np.arange(1, 25, dtype=np.float32).reshape(4, 6), "fc.weight")
weight.doc_string = "dense weight"
bias = helper.make_tensor("fc.bias", TensorProto.FLOAT, [6], [0.5, -1.5, 2.0, 3.25, -0.125, 1e-7])
steps = helper.make_tensor("steps", TensorProto.INT64, [3], [1, -2, 300000])
external = helper.make_tensor("big", TensorProto.FLOAT, [1024], [], raw=False)
external.data_location = TensorProto.EXTERNAL
for key, value in [("location", "big.bin"), ("offset", "4096"), ("length", "4096")]:
    entry = external.external_data.add()
    entry.key = key
    entry.value = value

nodes = [
    helper.make_node(
        "If", ["flag"], ["x2"], name="Model/cond", then_branch=then_graph, else_branch=else_graph
    ),
    helper.make_node("MatMul", ["x2", "fc.weight"], ["h"], name="Model/h", doc_string="projection"),
    helper.make_node("Add", ["h", "fc.bias"], ["h#2"], name="Model/h#2"),
    helper.make_node(
        "Gemm", ["h#2", "w2", ""], ["g"], name="Model/Gemm", alpha=0.5, transB=1, doc_string="optional C absent"
    ),
    helper.make_node(
        "ReduceSum", ["g", "steps"], ["s"], name="Model/s", keepdims=1, noop_with_empty_axes=1
    ),
    helper.make_node(
        "Block", ["s"], ["y", "aux"], name="Model/Block", domain="sinnd.local", heads=8, mode="causal",
        scales=[1.0, 0.5], ints=[1, -1, 2], names=["a", "b"],
    ),
]
nodes[1].metadata_props.add(key="sinnd.label", value="project")
nodes[5].metadata_props.add(key="sinnd.group", value="Stem")

graph = helper.make_graph(
    nodes,
    "Model",
    [
        helper.make_tensor_value_info("x", TensorProto.FLOAT, ["N", 4], doc_string="input batch"),
        helper.make_tensor_value_info("flag", TensorProto.BOOL, []),
        helper.make_tensor_value_info("w2", TensorProto.FLOAT, [None, 6]),
        helper.make_tensor_value_info("tokens", TensorProto.INT64, None),
    ],
    [
        helper.make_tensor_value_info("y", TensorProto.FLOAT, ["N", 6]),
        helper.make_value_info("aux", helper.make_sequence_type_proto(
            helper.make_tensor_type_proto(TensorProto.FLOAT, ["N"]))),
    ],
    initializer=[weight, bias, steps, external],
    doc_string="model graph",
    value_info=[
        helper.make_tensor_value_info("h", TensorProto.FLOAT, ["N", 6]),
        helper.make_value_info("opt", helper.make_optional_type_proto(
            helper.make_tensor_type_proto(TensorProto.FLOAT, [2]))),
    ],
)
graph.metadata_props.add(key="sinnd.model", value="Model")

block = helper.make_function(
    "sinnd.local",
    "Block",
    ["x"],
    ["y", "aux"],
    [
        helper.make_node("Relu", ["x"], ["y"], name="Block/y"),
        helper.make_node("SequenceConstruct", ["x"], ["aux"], name="Block/aux"),
    ],
    [helper.make_opsetid("", 23)],
    ["heads", "mode"],
    doc_string="block layer",
)
block.attribute_proto.append(helper.make_attribute("scales", [1.0, 0.5]))

model = helper.make_model(
    graph,
    opset_imports=[helper.make_opsetid("", 23), helper.make_opsetid("sinnd.local", 1)],
    ir_version=11,
    producer_name="reference.py",
    producer_version="1",
    doc_string="codec reference model",
    functions=[block],
)
model.metadata_props.add(key="source", value="reference.py")

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "reference.onnx"), "wb") as file:
    file.write(model.SerializeToString())
