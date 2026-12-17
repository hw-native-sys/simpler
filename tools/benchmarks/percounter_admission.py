# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Generate a per-call admission contract and per-call report from a compiled graph.

Run once per bound callable with its kernel catalog, orchestration, wrappers
and one deps.json per rank. For a table-driven submit, pass the existing
C/V/MIX schedule CSV and JSON incores catalog. Its kernel slots identify
calls; only the orchestration and implementation checks can certify them.
The callable fingerprint is an output binding supplied by the packer; it has
no bearing on admission. Use a coherent capture of a single compilation and
launch configuration, with all ranks' bound tensor views. Recompute on changes
to layouts or communication contracts. Only plain generated wrappers and the
documented subset of textual IR are analyzed; unsupported calls remain fixed.
"""

import argparse
import ast
import csv
import json
import math
import re
import tarfile
from collections import Counter, defaultdict
from graphlib import TopologicalSorter
from pathlib import Path

LOCAL_OPS = set(
    """
addptr alloc_tile castptr cmo.cacheinvalid declare_local_array load local_array_get local_array_set
make_tensor_view partition_view set_validshape store subview tile_buf_addr barrier fence.barrier_all
tadd tadds tci tcmp tcmps tcolexpand tcolmax tcolsum tcvt tdivs texp texpands textract tfillpad
tgetval tinsert tload tmatmul tmatmul.acc tmatmul.mx tmatmul.mx.acc tmax tmaxs tmins tmov tmul
tmuls tneg treshape trowargmax trowexpandadd trowmax trowmin trowsum trsqrt tsel tsels tsetval
tshrs tsort32 tstore tsub tsubs wait_flag set_flag wait_flag_dyn set_flag_dyn vecscope
""".split()
)
VECTOR_OPS = set(
    """
create_mask group_broadcast pset vabs vadd vadds vand vbrc vcadd vchist vci vcmax vcmin vcmp
vcmps vcvt vdintlv vdiv vdup vexp vgather vinterpret_cast vintlv vld vldr vln vload vmax vmaxs
vmin vmins vmul vmula vmuls vneg vnot vor vscatter vsel vselr vshls vshrs vsqrt vst vstore
vsub vxor
""".split()
)
SIZES = dict(
    FLOAT32=4, BFLOAT16=2, FLOAT16=2, INT32=4, INT16=2, UINT16=2, INT64=8, UINT8=1, INT8=1, FP8E4M3FN=1, FP8E8M0=1
)
PLAIN_ARG = re.compile(
    r"\s*\.\s*(?:add_(?:input|inout|output|scalar|scalars)|set_dependencies|launch_spec\.set_block_num)\s*\("
)


def kernel_catalog(path):
    if path.suffix == ".json":
        rows = json.loads(path.read_text())["incores"]
    else:
        tree = ast.parse(path.read_text())
        values = [
            s.value
            for s in tree.body
            if isinstance(s, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "KERNELS" for t in s.targets)
        ]
        if len(values) != 1 or not isinstance(values[0], ast.List):
            raise ValueError("expected one literal KERNELS list")
        # Other config fields may contain Python expressions such as Path(...).
        rows = [
            {
                k.value: ast.literal_eval(v)
                for k, v in zip(row.keys, row.values)
                if isinstance(k, ast.Constant) and k.value in ("func_id", "name", "core_type")
            }
            for row in values[0].elts
        ]
    catalog = {}
    for row in rows:
        key = row["func_id"]
        if type(key) is not int or key < 0 or key in catalog:
            raise ValueError("invalid or duplicate func_id")
        catalog[key] = (row["name"], row["core_type"])
    return catalog


def schedule_shapes(path, graphs, catalog):
    """Read the existing C/V/MIX schedule CSV and bind its rows to each rank's actual launches."""
    rows = []
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            cube, vector = int(row["aic"]), int(row["aiv"])
            kind = row["kind"]
            if (kind, cube >= 0, vector >= 0) not in {("C", True, False), ("V", False, True), ("MIX", True, True)}:
                raise ValueError("schedule kind disagrees with kernel slots")
            shape = (cube, vector, vector if kind == "MIX" else -1)
            for key, role in zip(shape, ("aic", "aiv", "aiv"), strict=True):
                if key != -1 and (key not in catalog or catalog[key][1] != role):
                    raise ValueError("schedule kernel is unregistered or has the wrong role")
            blocks = int(row["blocks"])
            if blocks < 1 or row["sync_start"] not in ("0", "1") or row["early_dispatch"] not in ("0", "1"):
                raise ValueError("invalid schedule launch fields")
            rows.append((shape, blocks, row["sync_start"] == "1", row["early_dispatch"] == "1"))
    for rank, graph in enumerate(graphs):
        tasks = sorted(graph["tasks"], key=lambda task: int(task["task_id"]))
        for task, (shape, blocks, sync, early) in zip(tasks, rows, strict=True):
            if (
                tuple(task["kernel_ids"]) != shape
                or task["block_num"] != blocks
                or task["early_dispatch"] != early
                or ("sync_start" in task and task["sync_start"] != sync)
            ):
                raise ValueError(f"schedule disagrees with rank {rank} task {task['task_id']}")
    return {shape for shape, _, _, _ in rows}


def ordinary_submissions(source, *, table_shapes=None):
    """Accept direct numeric submits with a fresh args object and only known setters."""
    source = re.sub(r"//[^\n]*|/\*.*?\*/", "", source, flags=re.S)
    sites = defaultdict(list)
    direct = r"\brt_submit_(aic|aiv)_task\s*\(\s*(\d+)\s*,\s*(\w+)\s*\)"
    if len(re.findall(r"\brt_submit_(?:aic|aiv)_task\s*\(", source)) != len(re.findall(direct, source)):
        raise ValueError("indirect role submission: cannot identify its target")
    mixed = defaultdict(list)
    for var, entries in re.findall(r"\bMixedKernels\s+(\w+)\s*=\s*\{([^}]+)\}", source):
        values = entries.split(",")
        if all(re.fullmatch(r"\s*-?\d+\s*", v) for v in values):
            mixed[var].append([int(v) for v in values])
    submits = [(role, int(key), var) for role, key, var in re.findall(direct, source)]
    generic = re.findall(r"\brt_submit_task\s*\(\s*(\w+)\s*,\s*(\w+)\s*\)", source)
    if len(generic) != len(re.findall(r"\brt_submit_task\s*\(", source)):
        raise ValueError("unresolved generic submit")
    if table_shapes is not None and (submits or len(generic) != 1):
        raise ValueError("schedule requires a single generic submission site")
    for group, var in generic:
        if table_shapes is not None and not mixed[group]:
            # The rank captures confirm the physical roles. The existing checks on
            # the args object still decide whether this submission site is plain.
            shapes = table_shapes
        elif len(mixed[group]) == 1 and len(mixed[group][0]) == 3:
            shapes = {tuple(mixed[group][0])}
            if table_shapes is not None and shapes != table_shapes:
                raise ValueError("schedule disagrees with literal submit shape")
        else:
            raise ValueError("unresolved generic submit shape")
        for shape in shapes:
            active = [(i, key) for i, key in enumerate(shape) if key >= 0]
            if len(active) == 1 and active[0][0] < 2:
                slot, key = active[0]
                submits.append((("aic", "aiv")[slot], key, var))
            elif len(active) > 1:
                submits.append(("mix", shape, var))
    for role, key, var in submits:
        refs = list(re.finditer(r"\b" + re.escape(var) + r"\b", source))
        sync_start = re.compile(r"\s*\.launch_spec\.set_require_sync_start\(\s*true\s*\)\s*;")
        known = sum(bool(PLAIN_ARG.match(source, m.end()) or sync_start.match(source, m.end())) for m in refs)
        fresh = len(re.findall(r"\bCoreTaskArgs\s+" + re.escape(var) + r"\s*;", source))
        # A second submit, alias, control setter or unfamiliar use fails closed.
        reason = None if fresh == 1 and len(refs) == known + 2 else "nonplain-or-unknown-submit"
        sites[key].append((role, reason))
    return sites


def read_ir(path):
    with tarfile.open(path) as archive:
        return {
            m.name: archive.extractfile(m).read().decode() for m in archive if m.isfile() and m.name.endswith(".pto")
        }


def ir_reason(name, files, wrapper, *, unit=None):
    mix_role = unit is not None
    unit = unit or name
    primary = files.get(f"ptoas/{unit}.pto")
    if primary is None:
        return "missing-implementation-ir"
    units = [primary, *(body for path, body in files.items() if path.startswith(f"vpto/{unit}/"))]
    functions = {}
    # Follow the generated ABI call, rather than relying on the spelling of an SSA name.
    if not wrapper:
        return "missing-abi-wrapper"
    entry = re.search(r"\bvoid kernel_entry\(__gm__ int64_t\* args\)\s*\{", wrapper)
    if not entry:
        return "unresolved-abi-forwarding"
    wrapper = wrapper[entry.end() :]
    # Only the generated tensor/scalar adapter is supported. A second call or
    # an unmodelled statement in the wrapper can conceal a wait or a side effect.
    plain_lines = [
        r"(?:[{}]|#if(?:def|ndef)? [\w!&|() <>]+|#endif)",
        r"pipe_barrier\(PIPE_ALL\);",
        r"set_atomic_none\(\);",
        r"set_ctrl\(sbitset[01]\(get_ctrl\(\), (?:pto::MAD_MODE_BIT|60)\)\);",
        r"int32_t \w+ = get_block_(?:idx|num)\(args\);",
        r"__gm__ Tensor\* \w+ = reinterpret_cast<__gm__ Tensor\*>\(args\[\d+\]\);",
        r"__gm__ \w+\* \w+ = reinterpret_cast<__gm__ \w+\*>\(\w+->buffer\.addr\) \+ \w+->start_offset;",
        r"union \{ uint64_t u64; \w+ val; \} \w+;",
        r"\w+\.u64 = args\[\d+\];",
        r"\w+ \w+ = \w+\.val;",
        r"\w+ \w+ = static_cast<\w+>\(\w+->(?:shapes|strides)\[\d+\]\);",
        re.escape(name) + r"\([\w, ]*\);",
    ]
    if mix_role:
        # Migration preserves AIV0 versus AIV1 within the destination cluster.
        plain_lines.append(r"int32_t \w+ = get_sub_block_id\(args\);")
    adapter = re.compile("|".join(f"(?:{rule})" for rule in plain_lines))
    for line in wrapper.splitlines():
        stmt = line.split("//")[0].strip()
        if stmt and not adapter.fullmatch(stmt):
            return "unproven-wrapper-effect"
    invocations = re.findall(r"^\s*" + re.escape(name) + r"\(([^()]+)\);", wrapper, re.M)
    for unit in units:
        body = None
        for raw in unit.splitlines():
            line = raw.split(" loc(")[0].split("//")[0].strip()
            if line.startswith("func.func "):
                match = re.match(r"func\.func (?:private )?@(\w+)\(", line)
                body = None
                if match and line.endswith("{"):
                    if match[1] in functions:
                        return "ambiguous-ir-definition"
                    body = functions[match[1]] = []
            elif body is not None:
                body.append(line)
    if len(invocations) != 1 or name not in functions:
        return "unresolved-abi-forwarding"
    # A pointer passed as an untracked scalar can address storage outside the
    # declared tensor views, even when the body only uses ordinary loads.
    signature = re.search(r"func\.func @" + re.escape(name) + r"\(([^)]*)\)", primary)
    actual = [arg.strip() for arg in invocations[0].split(",")]
    formal = signature[1].split(",") if signature else []
    if len(formal) != len(actual):
        return "unresolved-abi-forwarding"
    tensor_args = set(re.findall(r"\bTensor\*\s+(\w+)\s*=\s*reinterpret_cast<__gm__ Tensor\*>\(args\[\d+\]\)", wrapper))
    tensor_data = {
        v
        for v, desc in re.findall(
            r"\b(\w+)\s*=\s*reinterpret_cast<__gm__ [\w:]+\*>\((\w+)->buffer\.addr\)\s*\+\s*\2->start_offset;", wrapper
        )
        if desc in tensor_args
    }
    if any("!pto.ptr<" in arg and val not in tensor_data for arg, val in zip(formal, actual)):
        return "pointer-outside-declared-views"
    checked = set()

    def visit(symbol, active):
        if symbol in checked:
            return None
        if symbol not in functions or symbol in active:
            return "unresolved-or-recursive-call"
        for line in functions[symbol]:
            if line in ("", "}", "} else {", "return") or line.startswith("return "):
                continue
            stmt = re.sub(r"^%[\w%:, ]+ = ", "", line)
            match = re.match(r"[\w.]+", stmt)
            op = match[0] if match else stmt
            if op == "func.call":
                callee = re.match(r"func.call @(\w+)\(", stmt)
                reason = visit(callee[1], active | {symbol}) if callee else "indirect-call"
                if reason:
                    return reason
            elif op.startswith("arith.") or op in {
                "scf.for",
                "scf.if",
                "scf.yield",
                "builtin.unrealized_conversion_cast",
            }:
                continue
            elif op.removeprefix("pto.") in LOCAL_OPS and op.startswith("pto."):
                continue
            elif op.startswith("pto.vmi.") and op[8:] in VECTOR_OPS:
                continue
            else:
                return "unsupported-ir:" + op
        checked.add(symbol)
        return None

    return visit(name, set())


def ancestry(graph):
    parents = defaultdict(set)
    for e in graph["edges"]:
        parents[int(e["succ"])].add(int(e["pred"]))
    result = {}
    for task in TopologicalSorter(parents).static_order():
        direct = parents.get(task, set())
        result[task] = direct.union(*(result[p] for p in direct))
    return result


def extent(arg, bases):
    """Inclusive start, exclusive end; strided holes are conservatively included."""
    dims = list(zip(arg["shape"], arg["strides"], strict=True))
    width = SIZES[arg["dtype"]]
    if any(n < 0 for n, _ in dims):
        raise ValueError("negative tensor dimension")
    if not math.prod(n for n, _ in dims):
        return (0, 0, False)
    address = bases[arg["tensor_id"]] + int(arg["start_offset"]) * width
    if bases[arg["tensor_id"]] == 0:
        raise ValueError("nonempty view without a bound base address")
    lo = hi = address
    for n, stride in dims:
        delta = (n - 1) * stride * width
        lo += min(0, delta)
        hi += max(0, delta)
    return lo, hi + width, arg["type"] != "INPUT"


def analyze(graphs, catalog, sites, ir, wrappers):
    evidence = {}
    for k, (name, role) in catalog.items():
        calls = sites.get(k, [])
        if not calls or any(r != role or why for r, why in calls):
            reason = "nonplain-or-unknown-submit"
        else:
            reason = ir_reason(name, ir, wrappers.get((role, name), ""))
        evidence[k] = reason

    # A compiler can emit all physical roles into one .pto translation unit.
    # Index definitions (not declarations or arbitrary references) by symbol.
    units = defaultdict(list)
    for path, body in ir.items():
        if path.startswith("ptoas/"):
            for symbol in re.findall(r"^\s*func\.func (?:private )?@(\w+)\([^\n]*\{\s*$", body, re.M):
                units[symbol].append(Path(path).stem)
    for shape, calls in sites.items():
        if not isinstance(shape, tuple):
            continue
        reason = "nonplain-or-unknown-submit" if any(why for _, why in calls) else None
        for lane, k in enumerate(shape):
            if k < 0 or reason:
                continue
            if k not in catalog or catalog[k][1] != ("aic" if lane == 0 else "aiv"):
                reason = "incompatible-role"
            else:
                name, role = catalog[k]
                if len(units[name]) > 1:
                    reason = "ambiguous-ir-definition"
                else:
                    unit = units[name][0] if units[name] else name
                    reason = ir_reason(name, ir, wrappers.get((role, name), ""), unit=unit)
        evidence[shape] = reason

    reports = []
    for graph in graphs:
        reasons, ids = analyze_rank(graph, catalog, evidence)
        reports.append([dict(task=t, kernels=ids[t], reason=reason) for t, reason in sorted(reasons.items())])
    return reports


def graph_signature(graph):
    """Mirror the single ordinary Calendar phase, using global submission IDs."""
    tasks = {int(t["task_id"]): t for t in graph["tasks"]}
    bases = {v["tensor_id"]: int(v["buffer_addr"]) for v in graph["tensors"]}
    parents = defaultdict(set)
    for edge in graph["edges"]:
        parents[int(edge["succ"])].add(int(edge["pred"]))
    # Calendar folds dependency-only nodes before making a phase. Their
    # executable inputs remain visible even when the intermediate node is gone.
    visible = {}
    for t in TopologicalSorter(parents).static_order():
        visible[t] = {t} if t in tasks else set().union(*(visible[u] for u in parents[t]))
    digest = 0xCBF29CE484222325

    def word(value):
        nonlocal digest
        digest = ((digest ^ value) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF

    intervals = {}
    index = 0
    word(len(tasks))
    for t, task in sorted(tasks.items()):
        deps = sorted(set().union(*(visible[u] for u in parents[t])))
        for value in (
            t,
            *[k + 1 for k in task["kernel_ids"]],
            task["block_num"],
            task["early_dispatch"],
            len(deps),
            *deps,
        ):
            word(value)
        word(len(task["args"]))
        intervals[t] = []
        for arg in task["args"]:
            for char in arg["dtype"].encode("ascii"):
                word(char)
            word(0)
            word(len(arg["shape"]))
            word(int(arg["start_offset"]))
            for size, stride in zip(arg["shape"], arg["strides"], strict=True):
                word(size)
                word(stride)
            start, end, _ = extent(arg, bases)
            intervals[t].append((index, start, end))
            index += 1

    # The live heap may reuse physical storage between ordered calls. Match
    # the pairs that overlap without a dependency path, jointly on all views.
    ancestors = ancestry(graph)
    previous = []
    for t, views in intervals.items():
        for u in previous:
            if u in ancestors.get(t, ()):
                continue
            for i, lo, hi in views:
                for j, other_lo, other_hi in intervals[u]:
                    if max(lo, other_lo) < min(hi, other_hi):
                        word(i)
                        word(j)
        previous.append(t)
    return digest


def claim_contract(graphs, reports, fingerprint):
    # Identical layouts share a record. If their declarations differ, a bit
    # is enabled only when every indistinguishable rank certified that call.
    variants = {}
    keys = []
    for graph, rows in zip(graphs, reports, strict=True):
        key = graph_signature(graph)
        keys.append(key)
        mask = [row["reason"] is None for row in rows]
        if key in variants:
            mask = [a and b for a, b in zip(variants[key], mask, strict=True)]
        variants[key] = mask
    for key, rows in zip(keys, reports, strict=True):
        for row, allowed in zip(rows, variants[key], strict=True):
            if row["reason"] is None and not allowed:
                row["reason"] = "same-call-rejected-on-indistinguishable-rank"
    lines = [f"per-call-v1 {fingerprint:016x}"]
    for key, mask in sorted(variants.items()):
        bits = "".join("1" if bit else "0" for bit in mask)
        lines.append(f"{key:016x} {bits or '-'}")
    return "\n".join(lines) + "\n"


def analyze_rank(graph, catalog, evidence):
    parents = ancestry(graph)
    bases = {t["tensor_id"]: int(t["buffer_addr"]) for t in graph["tensors"]}
    reasons, views, ids = {}, {}, {}
    for task in graph["tasks"]:
        t = int(task["task_id"])
        slots = [(i, k) for i, k in enumerate(task["kernel_ids"]) if k >= 0]
        ids[t] = [k for _, k in slots]
        if t in reasons or any(k not in catalog for _, k in slots):
            raise ValueError("duplicate task or unregistered kernel")
        if len(slots) > 1:
            reason = evidence.get(tuple(task["kernel_ids"]), "nonplain-or-unknown-submit")
        elif len(slots) != 1 or slots[0][0] not in (0, 1):
            reason = "cooperative-or-control-task"
        else:
            i, k = slots[0]
            reason = evidence[k] if catalog[k][1] == ("aic", "aiv")[i] else "incompatible-role"
        if task.get("early_dispatch") or task.get("has_predicate") or task.get("may_defer"):
            reason = "special-launch"
        reasons[t] = reason
        views[t] = [extent(arg, bases) for arg in task["args"]]

    for t, reason in reasons.items():
        if reason:
            continue
        for u, other_views in views.items():
            if u == t or u in parents.get(t, ()) or t in parents.get(u, ()):
                continue
            if any(
                max(start, other_start) < min(end, other_end) and (writes or other_writes)
                for start, end, writes in views[t]
                for other_start, other_end, other_writes in other_views
            ):
                reasons[t] = f"unordered-overlapping-access:{u}"
                break
    return reasons, ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("config", "wrappers", "orchestration", "out"):
        parser.add_argument("--" + flag, required=True, type=Path)
    parser.add_argument("--schedule", type=Path, help="C/V/MIX schedule CSV for a table-driven submission site")
    parser.add_argument("--ir", type=Path, help="PTO IR archive; calls without implementation evidence remain fixed")
    parser.add_argument("--graphs", required=True, nargs="+", type=Path)
    parser.add_argument("--fingerprint", required=True, type=lambda s: int(s, 16))
    args = parser.parse_args()
    if not 0 < args.fingerprint < 2**64:
        parser.error("expected a nonzero 64-bit callable fingerprint")
    graphs = [json.loads(p.read_text()) for p in args.graphs]
    catalog = kernel_catalog(args.config)
    shapes = schedule_shapes(args.schedule, graphs, catalog) if args.schedule else None
    reports = analyze(
        graphs,
        catalog,
        ordinary_submissions(args.orchestration.read_text(), table_shapes=shapes),
        read_ir(args.ir) if args.ir else {},
        {(p.parent.name, p.stem): p.read_text() for p in args.wrappers.glob("*/*.cpp")},
    )
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "contract.txt").write_text(claim_contract(graphs, reports, args.fingerprint))
    (args.out / "decisions.json").write_text(json.dumps(reports, indent=2) + "\n")
    for rank, rows in enumerate(reports):
        print(rank, Counter(row["reason"] and row["reason"].split(":")[0] or "candidate" for row in rows))


if __name__ == "__main__":
    main()
