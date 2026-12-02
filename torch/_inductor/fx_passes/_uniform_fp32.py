# mypy: allow-untyped-defs
"""Prove closed FP32 components before the uniform folder executes them."""

import struct
from dataclasses import dataclass

import torch
from torch._inductor.fx_utils import get_node_storage
from torch._subclasses.fake_tensor import FakeTensor


aten = torch.ops.aten


@dataclass(frozen=True)
class Fact:
    root: torch.fx.Node
    bits: int
    storage: int

    def scalar(self) -> float:
        return struct.unpack(">f", struct.pack(">I", self.bits))[0]


def literal_bits(value):
    if type(value) not in (float, int):
        return None
    try:
        binary = struct.pack(">f", value)
    except (OverflowError, struct.error):
        return None
    word = struct.unpack(">I", binary)[0]
    if 0x00800000 <= word < 0x7F800000 and struct.unpack(">f", binary)[0] == value:
        return word
    return None


def fp32_cuda(node):
    value = node.meta.get("val")
    if (
        type(value) is FakeTensor
        and value.layout == torch.strided
        and value.device.type == "cuda"
        and value.dtype == torch.float32
        and not value.is_conj()
        and not value.is_neg()
        and all(type(dim) is int and dim >= 0 for dim in value.shape)
    ):
        return value
    return None


def static_shape(shape):
    return isinstance(shape, (tuple, list)) and all(
        type(dim) is int and dim >= 0 for dim in shape
    )


def from_placeholder(node, device):
    if type(node) is not torch.fx.Node:
        return False
    value = fp32_cuda(node)
    if value is None or value.device != device:
        return False
    if node.op == "placeholder":
        return True
    if (
        node.op != "call_function"
        or node.target is not aten.select.int
        or node.kwargs
        or len(node.args) != 3
    ):
        return False
    parent, dim, index = node.args
    return (
        type(dim) is int
        and type(index) is int
        and type(parent) is torch.fx.Node
        and parent.op == "placeholder"
        and (base := fp32_cuda(parent)) is not None
        and base.device == device
    )


def safe_exit(node, user, device):
    if user.op == "output":
        return True
    if (
        user.op != "call_function"
        or user.target is not aten.add.Tensor
        or len(user.args) != 2
    ):
        return False
    alpha = user.kwargs.get("alpha", 1)
    if set(user.kwargs) - {"alpha"} or type(alpha) is not int or alpha != 1:
        return False
    first, second = user.args
    value = fp32_cuda(user)
    return (
        value is not None
        and value.device == device
        and (
            (first is node and from_placeholder(second, device))
            or (second is node and from_placeholder(first, device))
        )
    )


def discover(graph, mutated_storages):
    if not graph.find_nodes(op="call_function", target=aten.full.default, sort=False):
        return {}
    facts = {}
    for node in graph.nodes:
        if node.op != "call_function":
            continue
        target = node.target
        if not any(
            target is candidate
            for candidate in (
                aten.full.default,
                aten.view.default,
                aten.neg.default,
                aten.abs.default,
            )
        ):
            continue
        value = fp32_cuda(node)
        if value is None:
            continue
        storage = get_node_storage(node)
        if storage is None or storage in mutated_storages:
            continue
        if target is aten.full.default:
            if len(node.args) != 2 or not static_shape(node.args[0]):
                continue
            device = node.kwargs.get("device")
            layout = node.kwargs.get("layout")
            pin_memory = node.kwargs.get("pin_memory")
            if (
                node.kwargs.get("dtype") is not torch.float32
                or type(device) is not torch.device
                or device != value.device
                or (layout is not None and layout is not torch.strided)
                or (pin_memory is not None and pin_memory is not False)
                or set(node.kwargs) - {"dtype", "device", "layout", "pin_memory"}
            ):
                continue
            bits = literal_bits(node.args[1])
            if bits is not None:
                facts[node] = Fact(node, bits, storage)
            continue

        if node.kwargs or len(node.args) != (2 if target is aten.view.default else 1):
            continue
        source = node.args[0]
        if type(source) is not torch.fx.Node or source not in facts:
            continue
        previous = facts[source]
        if value.device != source.meta["val"].device:
            continue
        if target is aten.view.default:
            if static_shape(node.args[1]) and storage == previous.storage:
                facts[node] = previous
        elif storage != previous.storage:
            bits = (
                previous.bits ^ 0x80000000
                if target is aten.neg.default
                else previous.bits & 0x7FFFFFFF
            )
            facts[node] = Fact(previous.root, bits, storage)

    if not facts:
        return facts
    blocked = set()
    storages = {}
    for node, fact in facts.items():
        if fact.storage in storages:
            prior = storages[fact.storage]
            if prior is not fact:
                blocked.update((prior.root, fact.root))
        storages[fact.storage] = fact
        for use in node.users:
            if use in facts and facts[use].root is fact.root:
                continue
            if not safe_exit(node, use, node.meta["val"].device):
                blocked.add(fact.root)
    for node in graph.nodes:
        if node in facts or node.op == "output":
            continue
        value = node.meta.get("val")
        if type(value) in (FakeTensor, torch.Tensor):
            storage = get_node_storage(node)
            if storage is None and value.device.type == "cuda":
                return {}
            if (alias := storages.get(storage)) is not None:
                blocked.add(alias.root)
        elif type(value) not in (
            type(None),
            int,
            float,
            bool,
            torch.SymInt,
            torch.SymFloat,
            torch.SymBool,
        ):
            return {}
    return {node: fact for node, fact in facts.items() if fact.root not in blocked}
