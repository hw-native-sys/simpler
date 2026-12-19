# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Reusable compilation/registration interface; Worker ownership stays with the caller."""

from dataclasses import dataclass
from pathlib import Path

from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable, CoreCallable

from simpler_setup.kernel_compiler import KernelCompiler


class Compiler(KernelCompiler):
    def __init__(self, platform, *, recipes_dispatch):
        super().__init__(platform)
        self.recipes_dispatch = recipes_dispatch

    def _sim_incore_compile_flags(self, core_type):
        return [
            *super()._sim_incore_compile_flags(core_type),
            *(["-DDSV41_GATE_RECIPES_DISPATCH"] if self.recipes_dispatch else []),
        ]


@dataclass
class Program:
    core: object
    orchestration: bytes
    directory: object

    @property
    def children(self):
        return [(238, self.core), (219, self.directory)]

    def register(self, worker):
        return worker.register(
            ChipCallable.build(
                signature=[D.INOUT] * 120 + [D.IN] * 81 + [D.INOUT] + [D.SCALAR] * 10,
                func_name="aicpu_orchestration_entry",
                config_name="aicpu_orchestration_config",
                binary=self.orchestration,
                children=self.children,
            )
        )


def build(platform="wsesim", *, build_dir, pto_isa_root=None, recipes_dispatch=True):
    from ...common.orchestration.transport import build_directory  # noqa: PLC0415

    root = Path(__file__).parent / "kernels"
    Path(build_dir).mkdir(parents=True, exist_ok=True)
    compiler = Compiler(platform, recipes_dispatch=recipes_dispatch)
    core = CoreCallable.build(
        signature=[D.INOUT] + [D.IN] * 10 + [D.SCALAR] * 6,
        binary=compiler.compile_incore(
            str(root / "incore/kernel.cpp"),
            core_type="",
            build_dir=build_dir,
            pto_isa_root=pto_isa_root,
            extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
        ),
    )
    return Program(
        core,
        compiler.compile_orchestration(
            "host_build_graph", str(root / "orchestration/orchestration.cpp"), build_dir=build_dir
        ),
        build_directory(platform, build_dir=Path(build_dir) / "directory", pto_isa_root=pto_isa_root),
    )


def encode(inputs):
    """Encode complete source logical Gate operands with basic-L0 arithmetic mode."""
    import numpy as np  # noqa: PLC0415

    from ...common.host_binding import encode_bf16  # noqa: PLC0415
    from .kernels.orchestration.deploy import route_capacity  # noqa: PLC0415

    routes = inputs["options"]["slot_rows"]
    cap = route_capacity(routes)
    if len(routes) != 4 or sorted(map(tuple, routes[3])) != [(0, t) for t in range(8)]:
        raise ValueError("Gate requires three routed slots and the original shared slot")
    q, s = inputs["external_mx"]
    requests = np.zeros((4, cap, 2), "<u4")
    for slot, values in enumerate(routes):
        requests[slot, : len(values)] = np.asarray(values, "<u4").reshape(-1, 2)
    local = inputs.get("xffn", inputs.get("local"))
    payload = b"".join(
        (
            encode_bf16(np.asarray(inputs["weights"]).T),
            np.asarray(inputs["bias"], "<f4").tobytes(),
            np.ascontiguousarray(q, dtype="u1").tobytes(),
            np.ascontiguousarray(s, dtype="u1").tobytes(),
            requests.tobytes(),
            bytes(8 * 5120 * 2) if local is None else encode_bf16(local),
        )
    )
    return payload, cap, len(q), tuple(map(len, routes))


def prepare(worker, inputs, *, device_ids=(0, 1, 2, 3), placement=None, global_offset=0, frames=None, xoffset=57024):
    import numpy as np  # noqa: PLC0415
    from simpler.task_interface import DataType  # noqa: PLC0415

    from ...common import fixed_global_regions  # noqa: PLC0415
    from ...common.deployment import balanced_expert_placement  # noqa: PLC0415
    from ...common.exchange.native import upload  # noqa: PLC0415
    from ...common.host_binding import tensor_endpoint  # noqa: PLC0415
    from ...common.tensor_transfer import Endpoint  # noqa: PLC0415
    from .kernels.orchestration.deploy import prepare as prepare_binding  # noqa: PLC0415

    owners = tuple(
        30 * child + core for child, core, _device in balanced_expert_placement(device_ids, placement=placement)
    )
    memory = worker.device_memory(worker_id=0)
    if "hc_frames" in inputs:
        raise ValueError("Gate HC input requires its producer binding or logical xffn descriptors")
    source = None
    source_owners = owners[:80]
    producer = inputs.get("hc_binding")
    if producer is not None:
        if producer["worker"] is not worker or tuple(producer["device_ids"]) != tuple(device_ids):
            raise ValueError("Gate HC source belongs to another Worker or Device mapping")
        source_owners = tuple(producer["owners"][:80])
        source = producer["rank_frames"]
    normalized = dict(inputs)
    value = inputs.get("xffn", inputs.get("local"))
    if isinstance(value, dict) and "endpoints" in value:
        value = value["endpoints"]
    if isinstance(value, (tuple, list)) and value and isinstance(value[0], Endpoint):
        if len(value) != 80:
            raise ValueError("Gate xffn requires 80 logical owner descriptors")
        if any(endpoint.child not in range(4) or endpoint.core not in range(30) for endpoint in value):
            raise ValueError("Gate xffn source must name an actual selected Core")
        source = tuple(endpoint.tensor() for endpoint in value)
        source_owners = tuple(30 * endpoint.child + endpoint.core for endpoint in value)
        if any(endpoint.device_id != device_ids[endpoint.child] for endpoint in value):
            raise ValueError("Gate xffn source physical Device differs from Worker child mapping")
        xoffset = 0
        normalized.pop("xffn", None)
        normalized.pop("local", None)
    live = []
    if source is not None:
        for value, owner in zip(source, source_owners, strict=True):
            child, core = divmod(owner, 30)
            tensor_endpoint(
                value,
                worker.device_memory(worker_id=child),
                child=child,
                core=core,
                device_id=device_ids[child],
                allow_global=False,
            )
            memory.bind_input(value, shape=tuple(value.shapes), dtype=DataType.UINT8)
            live.append(("HC pending", *fixed_global_regions.native_span(value)))
    payload, cap, external, lengths = encode(normalized)
    address = memory.get_base_addr(memory="global") + global_offset
    fixed_global_regions.claim(worker, [("Gate complete operands", address.base, len(payload))], live=live)
    upload(worker, address, payload)
    weights = address.tensor((len(payload),), DataType.UINT8)
    result = prepare_binding(
        worker,
        dict(hc_frames=(weights,) * 80 if source is None else source, weights=weights),
        capacity=cap,
        external_rows=external,
        device_ids=device_ids,
        frames=frames,
    )
    control = np.zeros((4, 1024), "<u8")
    control[:, :120] = owners
    control[:, 120:124] = lengths
    routing = worker.create_buffer(control.nbytes)
    routing.host_view()[:] = control.tobytes()
    from .kernels.orchestration.deploy import layout  # noqa: PLC0415

    offsets = layout(cap)[0]
    result.update(
        worker=worker,
        owners=owners,
        routing=routing,
        source_count=1 if source is None else 80,
        xoffset=xoffset,
        next_global_offset=global_offset + len(payload),
        gate_offsets=tuple(offsets[name] for name in ("input_q", "input_s", "count", "map")),
        output_offsets={name: offsets[name] for name in ("selection", "count", "map", "pair", "input_q", "input_s")},
    )
    return result


def arguments(binding, child, *, group_ids):
    from simpler.task_interface import DataType, TaskArgs, TensorTransfer  # noqa: PLC0415
    from simpler.task_interface import TensorArgType as T  # noqa: PLC0415

    if len(group_ids) != 2 or len(set(group_ids)) != 2 or any(group not in range(8) for group in group_ids):
        raise ValueError("Gate needs two distinct Group IDs for the 80 score owners and all 120 dispatch owners")
    args = TaskArgs()
    for owner, value in enumerate(binding["frames"]):
        args.add_tensor(value, T.INOUT if owner // 30 == child else T.INPUT)
    for value in (*binding["hc_frames"], binding["weights"]):
        args.add_tensor(value, T.INPUT)
    args.add_tensor(
        binding["routing"].tensor((1024,), DataType.UINT64, byte_offset=child * 8192),
        T.INOUT,
        transfer=TensorTransfer.NONE,
    )
    ids = sum(group << (3 * i) for i, group in enumerate(group_ids))
    for value in (
        binding["capacity"],
        binding["external_rows"],
        child,
        *binding["device_ids"],
        ids,
        binding["source_count"],
        binding["xoffset"],
    ):
        args.add_scalar(value)
    return args


def output_bindings(worker, binding, *, observe_dispatch=False):
    """Expose the original source routing views after the outer completion."""
    import numpy as np  # noqa: PLC0415

    from ...common.fixed_global_regions import native_span  # noqa: PLC0415
    from ...common.tensor_transfer import Endpoint  # noqa: PLC0415

    control = np.frombuffer(binding["routing"].host_view(), "<u8", count=1024)
    if not control[128]:
        raise ValueError("Gate output directory is pending; observe the root completion first")
    owners = control[:120]
    offsets = dict(
        zip(("input_q", "input_s", "count", "map", "pair", "selection"), map(int, control[128:134]), strict=True)
    )
    cap = binding["capacity"]

    def endpoint(rank, field, size, delta=0):
        owner = int(owners[rank])
        child, core = divmod(owner, 30)
        base, _ = native_span(binding["frames"][owner])
        window = worker.device_memory(worker_id=child).get_base_addr(coreid=core)
        return Endpoint(
            window + (base - window.base) + offsets[field] + delta, size, child, core, binding["device_ids"][child]
        )

    result = dict(
        selected=tuple(endpoint(rank, "selection", 24) for rank in range(8)),
        weights=tuple(endpoint(rank, "selection", 24, 24) for rank in range(8)),
    )
    groups = tuple(tuple(range(30 * slot, 30 * slot + 24)) for slot in range(3)) + (
        tuple(range(90, 120)) + (24, 25, 54, 55, 84, 85),
    )
    for slot, members in enumerate(groups):
        result[f"slot{slot}_count"] = tuple(endpoint(rank, "count", 8) for rank in members)
        if observe_dispatch:
            result[f"slot{slot}_expert_input_q"] = tuple(endpoint(rank, "input_q", cap * 5120) for rank in members)
            result[f"slot{slot}_expert_input_s"] = tuple(endpoint(rank, "input_s", cap * 160) for rank in members)
        if slot == 3:
            continue
        root = members[0]
        result[f"slot{slot}_map"] = (endpoint(root, "map", cap * 8),)
        for row in range(cap):
            result[f"slot{slot}_index_{row}"] = (endpoint(root, "pair", 4, 8 * row),)
            result[f"slot{slot}_weight_{row}"] = (endpoint(root, "pair", 4, 8 * row + 4),)
    return result


def launch(worker, program, binding, *, group_ids, config=None):
    """Submit the four native Device calls once; the caller owns the outer wait."""
    from simpler.task_interface import CallConfig  # noqa: PLC0415

    handle = program.register(worker)
    calls = [arguments(binding, child, group_ids=group_ids) for child in range(4)]
    config = CallConfig() if config is None else config

    def root(orch, _args, _config):
        orch.submit_next_level_group(handle, calls, config, workers=list(range(4)))

    return worker.submit(root), (handle,)


def _endpoint(binding, tensor, child, core):
    from ...common.host_binding import tensor_endpoint  # noqa: PLC0415

    return tensor_endpoint(
        tensor,
        binding["worker"].device_memory(worker_id=child),
        child=child,
        core=core,
        device_id=binding["device_ids"][child],
        allow_global=False,
    )


def resident_outputs(binding):
    from .kernels.orchestration.deploy import layout  # noqa: PLC0415

    offsets, sizes, _total = layout(binding["capacity"])

    def field(rank, name):
        owner = binding["owners"][rank]
        return _endpoint(binding, binding["frames"][owner], owner // 30, owner % 30).slice(offsets[name], sizes[name])

    return dict(
        selection=tuple(field(rank, "selection") for rank in range(8)),
        slot_count=tuple(field(rank, "count") for rank in range(120)),
        slot_map=tuple(field(rank, "map") for rank in range(120)),
        expert_input_q=tuple(field(rank, "input_q") for rank in range(120)),
        expert_input_s=tuple(field(rank, "input_s") for rank in range(120)),
    )
