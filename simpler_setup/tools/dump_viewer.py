#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Args dump viewer — extract args from args.bin to txt files.

Filters (freely combinable):
    --task   Filter by task_id (hex, e.g. 0x0000000200000a00)
    --stage  Filter by stage (before / after)
    --role   Filter by role (input / output / inout)
    --arg    Filter by arg_index (int)

With no filters: lists all args.
With filters: lists matching args. Add --export to save them to txt.

Usage:
    # List all args (auto-picks the latest published execution under ./outputs/)
    python -m simpler_setup.tools.dump_viewer

    # List all args in a specific dump dir
    python -m simpler_setup.tools.dump_viewer outputs/<case>_<ts>/recording_0/execution_1/args_dump/

    # List before-dispatch inputs of task_id 0x... (latest dir)
    python -m simpler_setup.tools.dump_viewer --task 0x0000000200000a00 --stage before --role input

    # Export them to txt
    python -m simpler_setup.tools.dump_viewer outputs/<case>/recording_0/execution_1/ --stage before --export

    # Export a specific arg by index
    python -m simpler_setup.tools.dump_viewer outputs/<case>_<ts>/recording_0/execution_1/args_dump/ --index 42 --export
"""

from __future__ import annotations

import argparse
import struct
import sys
import tempfile
from pathlib import Path

from simpler_setup.tools.dfx_output import execution_prefix, read_args_dump_manifest, single_execution_directory

DTYPE_INFO = {
    "float32": ("f", 4),
    "float16": ("e", 2),
    "bfloat16": (None, 2),
    "int32": ("i", 4),
    "int64": ("q", 8),
    "uint64": ("Q", 8),
    "int16": ("h", 2),
    "uint16": ("H", 2),
    "int8": ("b", 1),
    "uint8": ("B", 1),
    "uint32": ("I", 4),
    "bool": ("?", 1),
}


def bfloat16_to_float32(raw: int) -> float:
    return struct.unpack("f", struct.pack("I", raw << 16))[0]


def read_arg_data(bin_path: Path, offset: int, size: int) -> bytes:
    if type(offset) is not int or type(size) is not int or offset < 0 or size < 0:
        raise ValueError("invalid payload range")
    with open(bin_path, "rb") as f:
        f.seek(0, 2)
        available = f.tell()
        if offset > available or size > available - offset:
            raise ValueError("payload range exceeds the named binary")
        f.seek(offset)
        data = f.read(size)
        if len(data) != size:
            raise ValueError("payload range changed while reading")
        return data


def decode_elements(data: bytes, dtype: str, count: int) -> list:
    dtype_lower = dtype.lower()
    fmt, elem_sz = DTYPE_INFO.get(dtype_lower, (None, 1))
    if dtype_lower == "bfloat16":
        return [bfloat16_to_float32(struct.unpack_from("H", data, i * 2)[0]) for i in range(count)]
    if fmt is None:
        return [f"0x{data[i]:02x}" for i in range(count)]
    return [struct.unpack_from(fmt, data, i * elem_sz)[0] for i in range(count)]


def format_element(val, dtype: str) -> str:
    dtype_lower = dtype.lower()
    if isinstance(val, float):
        if dtype_lower == "float32":
            return f"{val:.6g}"
        elif dtype_lower == "float16":
            return f"{val:.4g}"
        elif dtype_lower == "bfloat16":
            return f"{val:.3g}"
    return str(val)


def arg_filename(arg: dict, *, entry_index: int | None = None) -> str:
    stage_map = {"before_dispatch": "before", "after_completion": "after"}
    role_map = {"input": "in", "output": "out", "inout": "inout"}
    stage_str = stage_map.get(arg["stage"], arg["stage"])
    role_str = role_map.get(arg["role"], arg["role"])
    prefix = f"entry_{entry_index:06d}_" if entry_index is not None else ""
    return f"{prefix}task_{arg['task_id']}_{stage_str}_{role_str}{arg['arg_index']}.txt"


def write_arg(arg: dict, bin_path: Path | None, out):
    out.write(f"# task_id: {arg['task_id']}\n")
    out.write(f"# role: {arg['role']}\n")
    out.write(f"# stage: {arg['stage']}\n")
    out.write(f"# arg_index: {arg['arg_index']}\n")
    out.write(f"# dtype: {arg['dtype']}\n")
    out.write(f"# kind: {arg.get('kind', 'tensor')}\n")
    out.write(f"# is_contiguous: {arg['is_contiguous']}\n")
    out.write(f"# shape: {arg['shape']}\n")
    out.write(f"# strides: {arg['strides']}\n")
    out.write(f"# start_offset: {arg['start_offset']}\n")

    if arg.get("truncated"):
        out.write("# DATA TRUNCATED (tensor too large for arena)\n")

    if arg.get("host_discarded"):
        out.write("# DATA DISCARDED (host collection lost this payload)\n")
        return

    if arg.get("kind") == "scalar":
        val = arg.get("value")
        if arg.get("dtype", "").upper() == "BOOL":
            val = "true" if val else "false"
        out.write(f"# value: {val}\n")
        return

    bin_size = arg.get("bin_size", 0)
    if bin_size == 0:
        out.write("# (no data)\n")
        return

    if bin_path is None:
        raise ValueError("bin_path is None but bin_size > 0 (corrupt manifest?)")
    data = read_arg_data(bin_path, arg["bin_offset"], bin_size)
    shape = arg["shape"]
    numel = 1
    for d in shape:
        numel *= d
    if numel == 0:
        numel = 1

    _, elem_sz = DTYPE_INFO.get(arg["dtype"].lower(), (None, 1))
    max_from_bytes = len(data) // elem_sz
    numel = min(numel, max_from_bytes)

    elements = decode_elements(data, arg["dtype"], numel)
    formatted = [format_element(v, arg["dtype"]) for v in elements]

    out.write("\n# Overview:\n")
    col_width = max(len(s) for s in formatted) if formatted else 1
    last_dim = shape[-1] if shape else numel
    if last_dim == 0:
        last_dim = numel

    for i, s in enumerate(formatted):
        if i > 0 and (i % last_dim) == 0:
            out.write("\n")
        elif i > 0:
            out.write(" ")
        out.write(f"{s:>{col_width}}")
    out.write("\n")

    out.write("\n# Detail:\n")
    strides = [1] * len(shape)
    for d in range(len(shape) - 2, -1, -1):
        strides[d] = strides[d + 1] * shape[d + 1]

    for i, s in enumerate(formatted):
        idx = []
        rem = i
        for d in range(len(shape)):
            idx.append(rem // strides[d])
            rem %= strides[d]
        idx_str = ", ".join(str(x) for x in idx)
        out.write(f"[{idx_str}] {s}\n")


def export_arg(arg: dict, bin_path: Path | None, dump_dir: Path, *, entry_index: int | None = None):
    txt_dir = dump_dir / "txt"
    txt_dir.mkdir(exist_ok=True)
    fname = arg_filename(arg, entry_index=entry_index)
    txt_path = txt_dir / fname
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", dir=txt_dir, prefix=f".{fname}.", suffix=".tmp", delete=False
        ) as out:
            temporary_path = Path(out.name)
            write_arg(arg, bin_path, out)
        temporary_path.replace(txt_path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return txt_path


def collect_valid_values(tensors: list, field: str) -> list:
    return sorted(set(str(t[field]) for t in tensors))


def list_args(tensors: list, indices=None):
    print(
        f"{'idx':>6}  {'task_id':>18}  {'stage':>7}  {'role':>5}"
        f"  {'arg':>3}  {'dtype':>8}  {'shape':<20}  {'bytes':>10}"
    )
    print("-" * 100)
    for i, t in zip(range(len(tensors)) if indices is None else indices, tensors):
        stage_short = "before" if t["stage"] == "before_dispatch" else "after"
        status = " DISCARDED" if t.get("host_discarded") else ""
        print(
            f"{i:>6}  {t['task_id']:>18}  {stage_short:>7}  {t['role']:>5}  "
            f"{t['arg_index']:>3}  {t['dtype']:>8}  {str(t['shape']):<20}  {t['bin_size']:>10}{status}"
        )


def _resolve_dump_dir(dump_dir_arg: str | None) -> Path:
    if dump_dir_arg is not None:
        directory = Path(dump_dir_arg)
        if (directory / "args_dump.json").is_file():
            return directory
        try:
            return single_execution_directory(directory) / "args_dump"
        except (FileNotFoundError, ValueError) as error:
            print(f"Error: {error}", file=sys.stderr)
            sys.exit(1)

    manifests = (
        path
        for path in Path("outputs").glob("**/recording_*/execution_*/args_dump/args_dump.json")
        if execution_prefix(path.parent.parent) is not None and path.is_file()
    )
    latest = max(manifests, key=lambda path: (path.stat().st_mtime_ns, path), default=None)
    if latest is None:
        print("Error: no published Args Dump found under outputs/", file=sys.stderr)
        sys.exit(1)
    print(f"Using latest dump directory: {latest.parent}")
    return latest.parent


def _apply_filters(tensors: list, args: argparse.Namespace) -> list:
    filtered = tensors

    if args.task:
        valid = collect_valid_values(tensors, "task_id")
        if args.task not in valid:
            print(f"Error: --task {args.task} not found.", file=sys.stderr)
            sample = valid[:5]
            print(f"  Valid task_ids (showing first {len(sample)}): {', '.join(sample)}", file=sys.stderr)
            sys.exit(1)
        filtered = [t for t in filtered if t["task_id"] == args.task]

    if args.stage:
        stage_map = {"before": "before_dispatch", "after": "after_completion"}
        if args.stage not in stage_map:
            print(f"Error: --stage must be 'before' or 'after', got '{args.stage}'", file=sys.stderr)
            sys.exit(1)
        filtered = [t for t in filtered if t["stage"] == stage_map[args.stage]]

    if args.role:
        valid_roles = {"input", "output", "inout"}
        if args.role not in valid_roles:
            print(f"Error: --role must be one of {valid_roles}, got '{args.role}'", file=sys.stderr)
            sys.exit(1)
        filtered = [t for t in filtered if t["role"] == args.role]

    if args.arg is not None:
        valid = collect_valid_values(filtered, "arg_index")
        if str(args.arg) not in valid:
            print(f"Error: --arg {args.arg} not found in current selection.", file=sys.stderr)
            print(f"  Valid arg_indices: {', '.join(valid)}", file=sys.stderr)
            sys.exit(1)
        filtered = [t for t in filtered if t["arg_index"] == args.arg]

    return filtered


def _read_manifest(dump_dir: Path) -> dict:
    manifest_path = dump_dir / "args_dump.json"
    if not manifest_path.exists():
        print(f"Error: args_dump.json not found in {dump_dir}", file=sys.stderr)
        sys.exit(1)

    return read_args_dump_manifest(manifest_path)


def main():
    parser = argparse.ArgumentParser(
        description="Args dump viewer — extract args from args.bin to txt files",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "dump_dir",
        nargs="?",
        default=None,
        help="Args Dump directory, execution directory or single-execution prefix (default: latest published dump)",
    )
    parser.add_argument("--task", "-t", help="Filter by task_id (e.g. 0x0000000200000a00)")
    parser.add_argument("--stage", "-s", help="Filter by stage (before / after)")
    parser.add_argument("--role", "-r", help="Filter by role (input / output / inout)")
    parser.add_argument("--arg", "-a", type=int, help="Filter by arg_index")
    parser.add_argument("--index", "-i", type=int, help="Select arg by index in manifest")
    parser.add_argument("--export", "-e", action="store_true", help="Export filtered args to txt")
    args = parser.parse_args()

    dump_dir = _resolve_dump_dir(args.dump_dir)
    manifest = _read_manifest(dump_dir)

    if manifest.get("recorded_window"):
        if sequence := manifest.get("execution_sequence"):
            print(f"Device execution {sequence}: raw samples, dropped records={manifest.get('dropped_records')}.")
        else:
            print("Recorded window: raw samples; aggregate device counts and dropped records are unknown.")
        print(f"Collection verdict: {manifest.get('collection_verdict', 'unknown')}")
        print(
            f"Observed losses: host_discarded_args={manifest.get('host_discarded_args', 0)}, "
            f"metadata_discarded_records={manifest.get('metadata_discarded_records', 0)}"
        )

    # Level 3 names args.bin only when orchestration marked at least one tensor
    # with Arg::dump(). Follow the manifest rather than inferring payload
    # availability from the level.
    bin_name = manifest.get("bin_file")
    bin_path = (dump_dir / bin_name) if bin_name else None
    args_data = manifest["args"]
    entry_indices = {id(arg): index for index, arg in enumerate(args_data)}

    filtered = _apply_filters(args_data, args)

    # --- Select by index ---
    if args.index is not None:
        if args.index < 0 or args.index >= len(args_data):
            print(f"Error: --index {args.index} out of range (0-{len(args_data) - 1})", file=sys.stderr)
            sys.exit(1)
        filtered = [args_data[args.index]]
        args.export = True  # --index always exports

    if not filtered:
        if (
            not args_data
            and manifest.get("recorded_window")
            and not any([args.task, args.stage, args.role, args.arg is not None])
        ):
            if sequence := manifest.get("execution_sequence"):
                print(f"No samples were exported for Device execution {sequence}.")
            else:
                print("No samples were exported in this recorded window.")
            return
        print("No args match the given filters.", file=sys.stderr)
        sys.exit(1)

    # --- Export or list ---
    has_filters = any([args.task, args.stage, args.role, args.arg is not None])

    if args.export or args.index is not None:
        for arg in filtered:
            txt_path = export_arg(
                arg,
                bin_path,
                dump_dir,
                entry_index=entry_indices[id(arg)] if manifest.get("recorded_window") else None,
            )
            print(f"Saved: {txt_path}")
        print(f"\nExported {len(filtered)} arg(s) to {dump_dir / 'txt/'}")
    else:
        if has_filters:
            print(f"Filtered: {len(filtered)}/{len(args_data)} args")
            print(f"Add --export to save these args to {dump_dir / 'txt/'}\n")
        list_args(filtered, [entry_indices[id(arg)] for arg in filtered])


if __name__ == "__main__":
    main()
