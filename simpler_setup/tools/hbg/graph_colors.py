# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Graph identity and colour for HBG L1/L2 Worker and Scheduler slices."""

from collections import Counter
from functools import cache
from zlib import crc32

from .task_id import Space, TaskId

# HSLuv hue/lightness pairs in Perfetto's default slice palette. The last
# shade is reserved for the outer handoff. Colours repeat if the palette fills.
_PALETTE = (
    ((36, 52), (32, 64), (36, 76)),
    ((152, 48), (152, 64), (148, 76)),
    ((312, 48), (312, 64), (308, 76)),
    ((196, 52), (192, 64), (196, 76)),
    ((76, 52), (72, 64), (76, 76)),
    ((8, 48), (8, 64), (12, 76)),
    ((244, 52), (248, 64), (244, 76)),
    ((280, 48), (280, 64), (280, 72)),
)


def _perfetto_hash_step(value, char):
    # Perfetto UI base/hash.ts multiplies a signed int32 in JS binary64.
    bits = int(float(value ^ ord(char)) * 16777619) & 0xFFFFFFFF
    return bits if bits < 0x80000000 else bits - 0x100000000


def _color_key(identity, target, used_hues=()):
    """Find a native correlation key with an available hue near the target shade."""
    state = 0x011C9DC5
    for char in identity + "/":
        state = _perfetto_hash_step(state, char)
    best_score = (True, 401)
    for suffix in range(8192):
        value = state
        for char in str(suffix):
            value = _perfetto_hash_step(value, char)
        hue = abs(value) % 360
        light = 40 + abs(_perfetto_hash_step(value, "x")) % 40
        difference = abs(hue - target[0])
        score = (hue in used_hues, min(difference, 360 - difference) + abs(light - target[1]))
        if score < best_score:
            best_score = score
            best = (f"{identity}/{suffix}", hue, light)
            if score == (False, 0):
                break
    return best


def _block_label(ref, token, block):
    task = f"{ref[1]}/t{ref[3]}" if ref else TaskId(int(token)).display()
    return f"{task} [{block}]"


def instance_palette(instances_by_rank):
    """Allocate hues once across all ranks and sequences in the output timeline."""
    identities = sorted(
        (rank, row["execution_sequence"], row["shell"], row["definition"])
        for rank, instances in instances_by_rank.items()
        for row in instances
    )
    colors = {}
    used_hues = set()
    for ordinal, (rank, sequence, shell, name) in enumerate(identities):
        # A near-golden-angle step separates consecutive invocations on the timeline.
        # Once all hues have been used, start a new pass at a different lightness.
        if len(used_hues) == 360:
            used_hues.clear()
        target = (ordinal * 137 % 360, (56, 68, 48)[ordinal // 360 % 3])
        key = rank, sequence, shell
        colors[key] = _color_key(f"graph-instance/{name}/{rank}/{sequence}/{shell}", target, used_hues)
        used_hues.add(colors[key][1])
    return colors


def _definition_families(names):
    families = {}
    occupied = set()
    for name in names:
        first = crc32(name.encode()) % len(_PALETTE)
        choices = ((first + i) % len(_PALETTE) for i in range(len(_PALETTE)))
        families[name] = next((i for i in choices if i not in occupied), first)
        occupied.add(families[name])
    return families


def _index_shells(instances, aliases):
    shells = {}
    counts = Counter()
    for item in sorted(instances, key=lambda item: (item["execution_sequence"], item["shell"])):
        shell, name = item["shell"], item["definition"]
        key = item["execution_sequence"], shell
        if key in shells or type(shell) is not int or shell < 0:
            raise ValueError("invalid or duplicate Graph shell in capture")
        shells[key] = (name, f"G{aliases[name]}#{counts[name]}")
        counts[name] += 1
    return shells


def apply_graph_colors(events, instances, definitions=(), *, color_by="graph", rank=0, palette=None):
    """Annotate the real Graph members and leave other tasks and inner waits alone."""
    names = sorted(set(definitions) | {item["definition"] for item in instances})
    shells = _index_shells(instances, {name: i for i, name in enumerate(names)})
    if color_by == "instance":
        instance_colors = palette if palette is not None else instance_palette({rank: instances})
    elif color_by == "graph":
        families = _definition_families(names)
    else:
        raise ValueError(f"unknown Graph colour mode: {color_by}")

    @cache
    def member(token, sequence):
        task = TaskId.parse(token)
        if task is None or task.space() != Space.SUB_TASK:
            return None
        shell = shells.get((sequence, task.parent_id()))
        return (*shell, task.parent_id(), task.local_id()) if shell is not None else None

    color_key = cache(_color_key)
    for event in events:
        worker = event["pid"] == 4 and event["cat"] == "event" and event["ph"] == "X"
        handoff = event["pid"] == 3 and event["cat"] == "calendar_handoff"
        if not (worker or handoff):
            continue
        args = event["args"]
        sequence = args["execution_sequence"]
        source = member(args.get("from_task"), sequence) if handoff else None
        dest = member(args.get("taskId") if worker else args.get("to_task"), sequence)
        if dest is None and source is None:
            continue

        if handoff:
            target = _block_label(dest, args["to_task"], args["to_block"])
            if "from_task" in args:
                origin = _block_label(source, args["from_task"], args["from_block"])
                event["name"] = f"{origin} → {target}"
            else:
                event["name"] = f"Prepare {target}"
            if source:
                args["from_graph_instance"] = source[1]
        if dest is None:
            continue
        if worker:
            token_label = TaskId(int(args["taskId"])).display()
            kernel = event["name"].removeprefix(token_label + "-").removesuffix(f"({token_label})")
            event["name"] = f"{dest[1]}/t{dest[3]} · {kernel}"

        name, instance, shell, local = dest
        if color_by == "instance":
            key, hue, light = instance_colors[rank, sequence, shell]
        else:
            shade = 2 if handoff else local % 2
            role = "handoff" if handoff else "task"
            identity = f"graph/{name}/{rank}/{sequence}/{shell}/{local}/{role}"
            key, hue, light = color_key(identity, _PALETTE[families[name]][shade])
        args.update(
            graph_definition=name,
            graph_instance=instance,
            graph_shell=shell,
            graph_local_task=local,
            graph_hue=hue,
            graph_lightness=light,
            correlation_id=key,
        )
