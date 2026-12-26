# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
import importlib
import json
import shutil
import stat
import struct
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from simpler_setup.tools import _core_swimlane_convert, core_swimlane
from simpler_setup.tools._core_swimlane_convert import TAIL_MARK, TASK_BASE, TASK_MASK, read_capture_metadata


@pytest.fixture(scope="module")
def decoder_library(tmp_path_factory):
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("requires a host C++ compiler")
    assert compiler is not None
    root = Path(__file__).resolve().parents[3]
    library = tmp_path_factory.mktemp("core_swimlane_decoder") / "decoder.so"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-shared",
            "-fPIC",
            f"-I{root / 'src/a5/platform/include'}",
            f"-I{root / 'src/common/platform/include'}",
            str(root / "src/a5/platform/shared/host/core_swimlane_trace_records.cpp"),
            "-o",
            str(library),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return library


@pytest.fixture
def raw_data():
    return struct.pack(
        "<8I", 0xE00003E8, 0xE0000000, 0xE0000000, 0xE0000000, 0xF0000005, 0xF0010005, 0xF0000005, 0xEFFFFFFF
    )


@pytest.fixture
def capture_metadata():
    return {
        "execution_sequence": 42,
        "recording_key": 23,
        "capture_mode": "continuous",
        "range_semantics": "best_effort",
        "system_counter_frequency_hz": 1_000_000_000,
        "aic_frequency_hz": 1_500_000_000,
        "aiv_frequency_hz": 1_200_000_000,
        "capture_complete": True,
        "raw_transport_complete": True,
        "cores": [
            {
                "physical_core_id": 107,
                "raw_bytes": 32,
                "core_type": 1,
                "worker_id": None,
                "task_marks": False,
                "run_retired": 1,
                "capture_complete": True,
            }
        ],
    }


def write_capture(path, raw, metadata):
    encoded = json.dumps(metadata).encode("utf-8")
    path.write_bytes(raw + encoded + struct.pack("<Q8s", len(encoded), b"CSWIM002"))


@pytest.fixture
def capture(tmp_path, raw_data, capture_metadata):
    path = tmp_path / "core_swimlane.bin"
    write_capture(path, raw_data, capture_metadata)
    return path


def test_core_swimlane_convert_requires_decoder_library(capture, capsys):
    with pytest.raises(SystemExit) as error:
        core_swimlane.main(["convert", str(capture)])

    assert error.value.code == 2
    assert "--decoder-library" in capsys.readouterr().err
    assert not (capture.parent / "perfetto").exists()


@pytest.mark.parametrize("ranked", [False, True])
def test_scene_renders_published_core_captures(
    tmp_path, raw_data, capture_metadata, decoder_library, monkeypatch, ranked
):
    from simpler_setup import runtime_builder  # noqa: PLC0415

    scene_test = importlib.import_module("simpler_setup.scene_test")

    runtime = "host_build_graph" if ranked else "tensormap_and_ringbuffer"
    roots = [tmp_path / "rank0/d2", tmp_path / "rank1/d3"] if ranked else [tmp_path]
    outputs = []

    def publish():
        for root in roots:
            for recording, sequence in ((0, 42), (1, 47)):
                path = root / f"recording_{recording}/execution_{sequence}/core_swimlane"
                path.mkdir(parents=True)
                write_capture(path / "core_swimlane.bin", raw_data, dict(capture_metadata, execution_sequence=sequence))
                outputs.append((path, sequence))

    def run(*_args, **kwargs):
        assert kwargs["enable_core_swimlane"]
        assert kwargs["output_prefix"] == str(tmp_path)
        if not ranked:
            publish()

    def get_binaries(name):
        assert name == runtime
        return SimpleNamespace(host_path=decoder_library)

    monkeypatch.setattr(runtime_builder, "RuntimeBuilder", lambda platform: SimpleNamespace(get_binaries=get_binaries))
    monkeypatch.setattr(scene_test, "build_output_prefix", lambda _: tmp_path)
    worker = SimpleNamespace(_config={"collect_across_runs": ranked}, flush_diagnostics=publish)
    scene = SimpleNamespace(_st_runtime=runtime, _run_and_validate=run)
    scene_test.run_class_cases(
        worker,
        scene,
        [{"name": "core"}],
        callable_obj=None,
        sub_handles={},
        rounds=1,
        skip_golden=False,
        enable_chip_swimlane=0,
        enable_core_swimlane=True,
        enable_dump_args=False,
        enable_pmu=0,
        enable_dep_gen=False,
        enable_scope_stats=False,
    )
    assert len(outputs) == len(roots) * 2
    for directory, sequence in outputs:
        assert {p.name for p in directory.iterdir()} == {"core_swimlane.bin", "perfetto", "records"}
        [output] = (directory / "perfetto").iterdir()
        assert output.name == "perfetto_core_107.json"
        assert json.loads(output.read_bytes())["metadata"]["execution_sequence"] == sequence
        assert stat.S_IMODE(output.stat().st_mode) == 0o600
        [record] = (directory / "records").iterdir()
        assert record.name == "ide_core_107.swimlane.json"
        doc = json.loads(record.read_bytes())
        assert doc["metadata"]["collection"]["execution_end"]["sequence"] == str(sequence)
        assert doc["segments"][0]["events"]["busy_intervals"] == [[0, "10", "15", 0]]


def test_render_conflict_retries_only_missing_files(raw_data, capture_metadata, decoder_library, tmp_path):
    prefix = tmp_path
    directory = prefix / "recording_0/execution_42/core_swimlane"
    directory.mkdir(parents=True)
    capture = directory / "core_swimlane.bin"
    core = capture_metadata["cores"][0]
    capture_metadata["cores"] = [dict(core, physical_core_id=i) for i in (1, 2, 3)]
    write_capture(capture, raw_data * 3, capture_metadata)
    original = capture.read_bytes()
    perfetto = directory / "perfetto"
    perfetto.mkdir()
    conflict = perfetto / "perfetto_core_2.json"
    conflict.write_text("keep")
    unrelated = directory / "perfetto_core_1.json"
    unrelated.write_text("keep")
    with pytest.raises(ValueError, match="already in use"):
        _core_swimlane_convert.convert(capture, None, decoder_library)
    assert conflict.read_text() == "keep"
    other = [perfetto / name for name in ("perfetto_core_1.json", "perfetto_core_3.json")]
    before = [trace.stat().st_ino for trace in other]
    conflict.unlink()
    _core_swimlane_convert.convert(capture, None, decoder_library)
    assert json.loads(conflict.read_bytes())["metadata"]["physical_core_id"] == 2
    assert [trace.stat().st_ino for trace in other] == before
    assert capture.read_bytes() == original
    assert unrelated.read_text() == "keep"


def test_core_swimlane_convert_reads_raw_capture(capture, decoder_library):
    published = capture.read_bytes()
    core_swimlane.main(["convert", str(capture.parent), "--decoder-library", str(decoder_library)])

    output = capture.parent / "perfetto/perfetto_core_swimlane.json"
    trace = json.loads(output.read_text())
    assert trace["metadata"]["format"] == "simpler_a5_core_swimlane_v2"
    assert trace["metadata"]["execution_sequence"] == 42
    assert trace["metadata"]["capture_complete"] is True
    assert trace["metadata"]["clock_domain"] == "device_syscnt"
    [process] = [e for e in trace["traceEvents"] if e["name"] == "process_name"]
    assert process["args"]["name"] == "A5 AIC physical 107 (device_syscnt)"
    [interval] = [e for e in trace["traceEvents"] if e["ph"] == "X"]
    assert interval["name"] == "SCALAR"
    assert interval["args"]["physical_core_id"] == 107
    assert interval["ts"] == pytest.approx(1 + 10 / 1500)
    assert interval["dur"] == pytest.approx(5 / 1500)
    assert sorted(capture.parent.iterdir()) == [capture, output.parent]
    assert list(output.parent.iterdir()) == [output]
    assert capture.read_bytes() == published


def test_core_swimlane_convert_gives_each_unanchored_core_its_own_trace(
    capture, capture_metadata, decoder_library, capsys
):
    # The first delta precedes the first observed STATE. The last STATE
    # closes the visible part of VECTOR and opens an end-clipped SCALAR.
    states = struct.pack("<4I", 0xF0020064, 0xF002006E, 0xF0010028, 0xF001001E)
    first = dict(capture_metadata["cores"][0], raw_bytes=len(states))
    capture_metadata["cores"] = [first, dict(first, physical_core_id=2, core_type=2)]
    write_capture(capture, states * 2, capture_metadata)

    core_swimlane.main(["convert", str(capture), "--decoder-library", str(decoder_library)])

    assert not (capture.parent / "perfetto/perfetto_core_swimlane.json").exists()
    [relative_dir] = capture.parent.glob("perfetto/perfetto_core_swimlane.relative-*")
    assert str(relative_dir) in capsys.readouterr().out
    assert {path.name for path in relative_dir.iterdir()} == {"perfetto_core_107.json", "perfetto_core_2.json"}
    for core_id, core_type, cycles_per_us in ((107, "AIC", 1500), (2, "AIV", 1200)):
        trace = json.loads((relative_dir / f"perfetto_core_{core_id}.json").read_text())
        assert trace["metadata"]["clock_domain"] == "core_relative"
        assert trace["metadata"]["physical_core_id"] == core_id
        assert trace["metadata"]["core_type"] == core_type
        [process] = [event for event in trace["traceEvents"] if event["name"] == "process_name"]
        assert process["args"]["name"] == f"A5 {core_type} physical {core_id} (core_relative)"
        assert trace["metadata"]["decode_complete"] is True
        assert trace["metadata"]["capture_complete"] is True
        intervals = [event for event in trace["traceEvents"] if event["ph"] == "X"]
        names = {e["tid"]: e["args"]["name"] for e in trace["traceEvents"] if e["name"] == "thread_name"}
        assert names == {0: "SCALAR", 1: "VECTOR"}
        assert [names[e["tid"]] for e in intervals] == ["VECTOR", "SCALAR"]
        assert [event["name"] for event in intervals] == ["VECTOR", "SCALAR"]
        assert [event["ts"] for event in intervals] == pytest.approx([0, 150 / cycles_per_us])
        assert [event["dur"] for event in intervals] == pytest.approx([150 / cycles_per_us, 30 / cycles_per_us])
        assert [event["args"]["clip_flags"] for event in intervals] == [1, 2]
        assert all(event["args"]["physical_core_id"] == core_id for event in intervals)
        assert all("block_id" not in event["args"] for event in intervals)


@pytest.mark.parametrize("anchored_busy", [True, False])
def test_core_swimlane_convert_keeps_a_zero_counter_anchor_separate_from_an_initial_state_prefix(
    capture, raw_data, capture_metadata, decoder_library, anchored_busy
):
    relative = struct.pack("<3I", 0xF0000005, 0xF0020005, 0xF0000005)
    anchored = struct.pack("<I", 0xE0000000) + raw_data[4:]
    if not anchored_busy:
        anchored = anchored[:16] + struct.pack("<2I", 0xF0000005, 0xEFFFFFFF)
    capture_metadata["cores"][0]["raw_bytes"] = len(relative) + len(anchored)
    write_capture(capture, relative + anchored, capture_metadata)
    output = capture.parent / "custom" / "trace.json"

    core_swimlane.main(["convert", str(capture), "--decoder-library", str(decoder_library), "-o", str(output)])

    trace = json.loads(output.read_text())
    assert trace["metadata"]["clock_domain"] == "device_syscnt"
    assert trace["metadata"]["decode_complete"] is True
    intervals = [e for e in trace["traceEvents"] if e["ph"] == "X"]
    if anchored_busy:
        [interval] = intervals
        assert interval["name"] == "SCALAR"
        assert interval["ts"] == pytest.approx(10 / 1500)
        assert interval["args"]["block_id"] == 0
    else:
        assert trace["traceEvents"] == []
    [relative_dir] = output.parent.glob("trace.relative-*")
    assert not (capture.parent / "perfetto").exists()
    relative_trace = json.loads((relative_dir / "perfetto_core_107.json").read_text())
    assert relative_trace["metadata"]["clock_domain"] == "core_relative"
    [relative_interval] = [event for event in relative_trace["traceEvents"] if event["ph"] == "X"]
    assert relative_interval["name"] == "VECTOR"
    assert relative_interval["ts"] == pytest.approx(5 / 1500)
    assert relative_interval["dur"] == pytest.approx(5 / 1500)

    _core_swimlane_convert.convert(capture, None, decoder_library)
    auto = json.loads((capture.parent / "perfetto/perfetto_core_107.json").read_text())
    assert [e for e in auto["traceEvents"] if e["ph"] == "X"] == intervals
    assert json.loads((capture.parent / "perfetto/perfetto_core_107.relative.json").read_text()) == relative_trace


def test_core_swimlane_convert_uses_metadata_order_and_marks_incomplete_cores(
    capture, raw_data, capture_metadata, decoder_library, capsys
):
    good = capture_metadata["cores"][0]
    capture_metadata["cores"].extend(
        (
            dict(good, physical_core_id=2, core_type=2),
            dict(good, physical_core_id=0, raw_bytes=0, capture_complete=False),
        )
    )
    other_core_data = struct.pack("<I", 0xE00007D0) + raw_data[4:]
    write_capture(capture, raw_data + other_core_data, capture_metadata)
    output = capture.parent / "custom" / "trace.json"
    output.parent.mkdir()
    output.write_text("previous")
    core_swimlane.main(["convert", str(capture), "--decoder-library", str(decoder_library), "-o", str(output)])

    trace = json.loads(output.read_text())
    assert trace["metadata"]["capture_complete"] is False
    assert trace["metadata"]["raw_transport_complete"] is False
    assert trace["metadata"]["decode_complete"] is True
    assert trace["metadata"]["incomplete_capture_cores"] == [0]
    assert "capture incomplete" in capsys.readouterr().err
    intervals = [e for e in trace["traceEvents"] if e["ph"] == "X"]
    assert [interval["args"]["physical_core_id"] for interval in intervals] == [107, 2]
    assert intervals[1]["ts"] == pytest.approx(2 + 10 / 1200)


def test_core_swimlane_convert_rolls_back_relative_outputs_if_anchored_publication_fails(
    capture, raw_data, capture_metadata, decoder_library
):
    mixed = struct.pack("<2I", 0xF0020005, 0xF0000005) + raw_data
    capture_metadata["cores"][0]["raw_bytes"] = len(mixed)
    write_capture(capture, mixed, capture_metadata)
    output = capture.parent / "perfetto/perfetto_core_swimlane.json"
    output.mkdir(parents=True)

    with pytest.raises(SystemExit) as error:
        core_swimlane.main(["convert", str(capture), "--decoder-library", str(decoder_library)])

    assert error.value.code == 1
    assert sorted(capture.parent.iterdir()) == [capture, output.parent]
    assert list(output.parent.iterdir()) == [output]


def test_core_swimlane_convert_rejects_capture_as_output(capture, decoder_library, capsys):
    with pytest.raises(SystemExit) as error:
        core_swimlane.main(["convert", str(capture), "--decoder-library", str(decoder_library), "-o", str(capture)])

    assert error.value.code == 1
    assert "output must differ from the capture" in capsys.readouterr().err
    assert read_capture_metadata(capture)["execution_sequence"] == 42


def test_core_swimlane_convert_rejects_only_untimed_core(capture, raw_data, capture_metadata, decoder_library, capsys):
    capture_metadata["aic_frequency_hz"] = 0
    write_capture(capture, raw_data, capture_metadata)

    with pytest.raises(SystemExit) as error:
        core_swimlane.main(["convert", str(capture), "--decoder-library", str(decoder_library)])

    assert error.value.code == 1
    assert "cannot convert core cycles to time" in capsys.readouterr().err
    assert not (capture.parent / "perfetto/perfetto_core_swimlane.json").exists()


def test_core_swimlane_convert_preserves_native_decode_status(capture, raw_data, capture_metadata, decoder_library):
    malformed = raw_data + b"\xff"
    capture_metadata["cores"][0]["raw_bytes"] = len(malformed)
    write_capture(capture, malformed, capture_metadata)
    core_swimlane.main(["convert", str(capture), "--decoder-library", str(decoder_library)])

    trace = json.loads((capture.parent / "perfetto/perfetto_core_swimlane.json").read_text())
    assert trace["metadata"]["capture_complete"] is False
    assert trace["metadata"]["raw_transport_complete"] is True
    assert trace["metadata"]["decode_complete"] is False
    [interval] = [e for e in trace["traceEvents"] if e["ph"] == "X"]
    assert interval["args"]["physical_core_id"] == 107


@pytest.mark.parametrize("alteration", ["short", "magic", "length", "overflow", "gap", "duplicate"])
def test_metadata_reader_checks_container_boundaries(capture, capture_metadata, raw_data, alteration):
    assert read_capture_metadata(capture) == capture_metadata
    if alteration == "overflow":
        capture_metadata["cores"][0]["raw_bytes"] = len(raw_data) + 1
        write_capture(capture, raw_data, capture_metadata)
    elif alteration == "gap":
        capture_metadata["cores"][0]["raw_bytes"] = len(raw_data) - 1
        write_capture(capture, raw_data, capture_metadata)
    elif alteration == "duplicate":
        capture_metadata["cores"].append(dict(capture_metadata["cores"][0], raw_bytes=0))
        write_capture(capture, raw_data, capture_metadata)
    else:
        encoded = capture.read_bytes()
        invalid = {
            "short": encoded[:15],
            "magic": encoded[:-1] + b"Z",
            "length": encoded[:-16] + struct.pack("<Q8s", len(encoded), b"CSWIM002"),
        }
        capture.write_bytes(invalid[alteration])

    with pytest.raises(ValueError):
        read_capture_metadata(capture)


def test_metadata_reader_rejects_an_oversized_footer(capture):
    size = (1 << 20) + 1
    with capture.open("wb") as stream:
        stream.seek(size)
        stream.write(struct.pack("<Q8s", size, b"CSWIM002"))

    with pytest.raises(ValueError, match="metadata length"):
        read_capture_metadata(capture)


@pytest.mark.parametrize("mark_id", [0, 4095])
def test_single_mark_without_configuration(capture, capture_metadata, decoder_library, mark_id):
    raw = struct.pack("<I", 0x40000001 | (mark_id << 16))
    capture_metadata["cores"][0]["raw_bytes"] = len(raw)
    write_capture(capture, raw, capture_metadata)

    core_swimlane.main(["convert", str(capture), "--decoder-library", str(decoder_library)])

    [trace_file] = capture.parent.glob("perfetto/perfetto_core_swimlane.relative-*/perfetto_core_107.json")
    trace = json.loads(trace_file.read_text())
    assert trace["metadata"]["clock_domain"] == "core_relative"
    assert trace["metadata"]["capture_complete"]
    [stamp] = [e for e in trace["traceEvents"] if e["ph"] != "M"]
    [track] = [e for e in trace["traceEvents"] if e["name"] == "thread_name"]
    assert track["tid"] == stamp["tid"]
    assert track["args"]["name"] == "mark_stamp"
    assert (stamp["name"], stamp["ts"], stamp["args"]["pipe"]) == (str(mark_id), 0, "MTE2")


def test_core_records_use_chip_worker_ids_without_renaming_physical_cores(
    capture, raw_data, capture_metadata, decoder_library
):
    mapping = [(9, 8, 1), (10, 9, 1), (0, 0, 1), (37, 32, 2)]
    core = capture_metadata["cores"][0]
    capture_metadata["cores"] = [
        dict(core, physical_core_id=physical, worker_id=worker, core_type=kind) for physical, worker, kind in mapping
    ]
    write_capture(capture, raw_data * len(mapping), capture_metadata)
    _core_swimlane_convert.convert(capture, None, decoder_library)
    merged = capture.with_suffix(".json")
    assert _core_swimlane_convert.convert(capture, merged, decoder_library) == (len(mapping), 0, None)
    names = {
        event["pid"]: event["args"]["name"]
        for event in json.loads(merged.read_bytes())["traceEvents"]
        if event["name"] == "process_name"
    }

    for physical, worker, kind in mapping:
        path = capture.parent / f"records/ide_core_{physical}.swimlane.json"
        meta = json.loads(path.read_bytes())["metadata"]
        assert (meta["physical_core_id"], meta["worker_id"]) == (physical, worker)
        trace = json.loads((capture.parent / f"perfetto/perfetto_core_{physical}.json").read_bytes())
        assert trace["metadata"]["worker_id"] == worker
        name = trace["traceEvents"][0]["args"]["name"]
        assert name == f"A5 {'AIC' if kind == 1 else 'AIV'} {worker} (physical {physical}, device_syscnt)"
        assert names[100000 + physical] == name


def test_bad_worker_mapping_keeps_physical_data(capture, capture_metadata, raw_data, decoder_library):
    workers = (8, 8, -1, True, 108, None, 0)
    capture_metadata["cores"] = [
        dict(capture_metadata["cores"][0], physical_core_id=i, worker_id=worker) for i, worker in enumerate(workers)
    ]
    write_capture(capture, raw_data * len(workers), capture_metadata)
    directory = capture.parent / "records"
    assert _core_swimlane_convert.export_records(capture, directory, decoder_library) == len(workers)
    for i in range(len(workers)):
        doc = json.loads((directory / f"ide_core_{i}.swimlane.json").read_bytes())
        assert doc["segments"]
        assert doc["metadata"]["worker_id"] == (0 if i == 6 else None)


def test_mixed_worker_mappings_label_unbound_physical_cores(capture, capture_metadata, raw_data, decoder_library):
    raw = struct.pack("<2I", 0xF0010001, 0xF0000002) + raw_data
    core = dict(capture_metadata["cores"][0], raw_bytes=len(raw))
    capture_metadata["cores"] = [
        dict(core, physical_core_id=9, worker_id=8),
        dict(core, physical_core_id=8, worker_id=None),
        dict(core, physical_core_id=3, worker_id=-1),
        dict(core, physical_core_id=4, worker_id=1),
        dict(core, physical_core_id=5, worker_id=1),
    ]
    write_capture(capture, raw * 5, capture_metadata)
    _core_swimlane_convert.convert(capture, None, decoder_library)
    merged = capture.with_suffix(".json")
    _, _, relative = _core_swimlane_convert.convert(capture, merged, decoder_library)
    assert relative is not None
    names = {
        event["pid"]: event["args"]["name"]
        for event in json.loads(merged.read_bytes())["traceEvents"]
        if event["name"] == "process_name"
    }
    assert names[100009] == "A5 AIC 8 (physical 9, device_syscnt)"
    for physical in (8, 3, 4, 5):
        assert names[100000 + physical] == f"A5 AIC physical {physical} (device_syscnt)"
        for path, domain in (
            (capture.parent / f"perfetto/perfetto_core_{physical}.json", "device_syscnt"),
            (capture.parent / f"perfetto/perfetto_core_{physical}.relative.json", "core_relative"),
            (relative / f"perfetto_core_{physical}.json", "core_relative"),
        ):
            trace = json.loads(path.read_bytes())
            assert trace["metadata"]["worker_id"] is None
            assert trace["traceEvents"][0]["args"]["name"] == f"A5 AIC physical {physical} ({domain})"


def test_core_records_require_boolean_capture_status(capture, raw_data, capture_metadata, decoder_library, caplog):
    core = capture_metadata["cores"][0]
    states = ["false", 1, 0, None, True, False]
    cores: list[dict] = [dict(core, physical_core_id=i, capture_complete=value) for i, value in enumerate(states)]
    cores.append(dict(core, physical_core_id=6))
    del cores[-1]["capture_complete"]
    cores.append(dict(core, physical_core_id=7, capture_complete="false", capture_error=3))
    capture_metadata["cores"] = cores
    write_capture(capture, raw_data * len(cores), capture_metadata)

    directory = capture.parent / "records"
    assert _core_swimlane_convert.export_records(capture, directory, decoder_library) == len(cores)
    for i, expected in enumerate([None, None, None, None, True, False, None, False]):
        doc = json.loads((directory / f"ide_core_{i}.swimlane.json").read_bytes())
        assert doc["metadata"]["collection"]["capture_complete"] is expected
        assert doc["segments"][0]["quality"] == ("complete" if expected is True else "unknown")
    assert "capture_complete" in caplog.text and "physical core 0" in caplog.text


def test_core_records_preserve_stamp_boundaries_and_cycle_precision(capture, capture_metadata, decoder_library, capsys):
    # A relative MARK and two identical START_STAMPs. One interval is clipped
    # at both ends, the next segment contains only a mark.
    stamp = [0xE0000001, 0xE0000000, 0xE0000000, 0xE0000020]
    words = [0x40070005, *stamp, 0xF0040008, 0xF004000D, *stamp, 0x2FFF000B, 0xEFFFFFFF]
    raw = struct.pack(f"<{len(words)}I", *words)
    capture_metadata["cores"][0]["raw_bytes"] = len(raw)
    capture_metadata["recording_key"] = 2**64 - 1
    write_capture(capture, raw, capture_metadata)

    core_swimlane.main(["convert", str(capture), "--decoder-library", str(decoder_library), "--records"])

    path = capture.parent / "records/ide_core_107.swimlane.json"
    doc = json.loads(path.read_bytes())
    assert path.read_text() == json.dumps(doc, separators=(",", ":"))
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert doc["format"] == "core_swimlane" and doc["version"] == 1
    meta = doc["metadata"]
    assert (meta["physical_core_id"], meta["core_type"], meta["lanes"][2]) == (107, "aic", "CUBE")
    assert meta["worker_id"] is None
    assert meta["collection"]["execution_end"] == {"recording_key": str(2**64 - 1), "sequence": "42"}
    assert meta["collection"]["status"] == "data"
    prefix, first, second = doc["segments"]
    assert prefix["anchor_syscnt"] is None
    assert prefix["events"] == {"marks": [[4, "0", 7]], "busy_intervals": []}
    for seg in (first, second):
        assert seg["anchor_syscnt"] == "9007199254740993" and seg["block_id"] == 0
        assert seg["frequency_source"] == "rated" and seg["core_frequency_hz"] == 1_500_000_000
        assert seg["quality"] == "complete"
    assert first["observed_ranges"] == [["8", "21"]]
    assert prefix["observed_ranges"] == second["observed_ranges"] == []
    assert first["events"] == {"busy_intervals": [[2, "8", "21", 3]], "marks": []}
    assert second["events"] == {"busy_intervals": [], "marks": [[2, "11", 4095]]}
    assert not (capture.parent / "perfetto").exists()
    assert "records" in capsys.readouterr().out


@pytest.mark.parametrize("capture_error", [0, 3])
@pytest.mark.parametrize("bad_word", [0x70000005, 0xDDDDDDDD])
def test_core_records_stop_at_last_trusted_sample_and_resume_at_next_stamp(
    capture, capture_metadata, decoder_library, bad_word, capture_error
):
    stamp = [0xE0000000] * 4
    words = [
        *stamp,
        0xF0000001,
        0xF0010001,
        0x40010003,
        bad_word,
        0xF0000005,
        0x40020001,
        *stamp,
        0xF0000002,
        0xF0040005,
        0xF0000002,
        0xEFFFFFFF,
    ]
    raw = struct.pack(f"<{len(words)}I", *words)
    capture_metadata["cores"][0].update(
        raw_bytes=len(raw), capture_error=capture_error, capture_complete=capture_error == 0
    )
    write_capture(capture, raw, capture_metadata)

    _core_swimlane_convert.convert(capture, None, decoder_library)

    doc = json.loads((capture.parent / "records/ide_core_107.swimlane.json").read_bytes())
    assert doc["metadata"]["collection"]["capture_complete"] is (capture_error == 0)
    assert doc["metadata"]["collection"]["decode_complete"] is False
    broken, healthy = doc["segments"]
    assert broken["quality"] == "partial"
    assert broken["events"] == {"busy_intervals": [[0, "2", "5", 2]], "marks": [[4, "5", 1]]}
    assert healthy["quality"] == ("unknown" if capture_error else "complete")
    assert healthy["events"] == {"busy_intervals": [[2, "7", "9", 0]], "marks": []}
    # The existing diagnostic trace still carries both raw marks.
    trace = json.loads((capture.parent / "perfetto/perfetto_core_107.json").read_bytes())
    assert [e["name"] for e in trace["traceEvents"] if e["ph"] == "i"] == ["1", "2"]


def test_core_records_span_first_to_last_decoded_event_even_when_all_pipes_idle(
    capture, capture_metadata, decoder_library
):
    # Keep both timed MARKs, including the one preceding the first STATE.
    raw = struct.pack("<4I", 0x40070009, 0xF000000A, 0xF0000046, 0x4008000B)
    stamp = struct.pack("<6I", 0xE0000000, 0xE0000000, 0xE0000000, 0xE0000000, 0xF000000A, 0xF0000046)
    raw += stamp + stamp
    capture_metadata["cores"][0]["raw_bytes"] = len(raw)
    write_capture(capture, raw, capture_metadata)

    _core_swimlane_convert.convert(capture, None, decoder_library)

    doc = json.loads((capture.parent / "records/ide_core_107.swimlane.json").read_bytes())
    prefix, first, second = doc["segments"]
    assert prefix["events"]["marks"] == [[4, "0", 7], [4, "91", 8]]
    assert first["anchor_syscnt"] == second["anchor_syscnt"] == "0"
    assert prefix["observed_ranges"] == [["0", "91"]]
    assert first["observed_ranges"] == second["observed_ranges"] == [["10", "80"]]
    assert all(not seg["events"]["busy_intervals"] for seg in (prefix, first, second))


def test_records_conflict_does_not_block_traces_or_other_cores(
    capture, raw_data, capture_metadata, decoder_library, caplog
):
    first = capture_metadata["cores"][0]
    capture_metadata["cores"].append(dict(first, physical_core_id=2, core_type=2))
    write_capture(capture, raw_data * 2, capture_metadata)
    directory = capture.parent / "records"
    directory.mkdir()
    conflict = directory / "ide_core_107.swimlane.json"
    conflict.write_text("unrelated")
    other = directory / "ide_core_2.swimlane.json"

    _core_swimlane_convert.convert(capture, None, decoder_library)

    assert "already in use" in caplog.text
    assert conflict.read_text() == "unrelated"
    for cid in (107, 2):
        assert (capture.parent / f"perfetto/perfetto_core_{cid}.json").is_file()
    assert json.loads(other.read_bytes())["metadata"]["core_type"] == "aiv"
    inode = other.stat().st_ino
    with pytest.raises(SystemExit) as exc:
        core_swimlane.main(["convert", str(capture), "--records", "--decoder-library", str(decoder_library)])
    assert exc.value.code == 1
    assert {conflict, other} == set(directory.iterdir())
    conflict.unlink()
    _core_swimlane_convert.convert(capture, None, decoder_library)
    assert conflict.is_file() and other.stat().st_ino == inode


def test_core_records_only_keeps_untimed_intervals_and_empty_statuses(
    tmp_path, capture, raw_data, capture_metadata, decoder_library
):
    first = capture_metadata["cores"][0]
    capture_metadata.update(aic_frequency_hz=0, system_counter_frequency_hz=0)
    capture_metadata["cores"] += [
        dict(first, physical_core_id=1, raw_bytes=0, core_type=0),
        dict(first, physical_core_id=2, raw_bytes=0, core_type=0, capture_error=2, capture_complete=False),
        dict(first, physical_core_id=3, raw_bytes=0),
        dict(first, physical_core_id=4, raw_bytes=0, capture_complete=None),
    ]
    write_capture(capture, raw_data, capture_metadata)
    directory = tmp_path / "custom"
    core_swimlane.main(
        ["convert", str(capture.parent), "--decoder-library", str(decoder_library), "--records", "-o", str(directory)]
    )

    assert not (directory / "ide_core_1.swimlane.json").exists()
    for cid, status in [(2, "failed"), (3, "empty"), (4, "unknown")]:
        doc = json.loads((directory / f"ide_core_{cid}.swimlane.json").read_bytes())
        assert doc["metadata"]["collection"]["status"] == status
        assert doc["metadata"]["collection"]["decode_complete"] is None
        assert doc["segments"] == []
    doc = json.loads((directory / "ide_core_107.swimlane.json").read_bytes())
    assert doc["metadata"]["system_counter_frequency_hz"] is None
    assert {"rank", "run_id", "device_id"}.isdisjoint(doc["metadata"]["collection"])
    [seg] = doc["segments"]
    assert seg["core_frequency_hz"] is None and seg["frequency_source"] == "unknown"
    assert seg["events"]["busy_intervals"] == [[0, "10", "15", 0]]
    assert seg["observed_ranges"] == [["5", "15"]]


def test_task_mark_contract_matches_device():
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("requires a host C++ compiler")
    root = Path(__file__).resolve().parents[3]
    contract = f"""
#include "common/core_swimlane_profiling.h"
using namespace simpler::dfx;
static_assert(TASK_MARK_BASE == {TASK_BASE} && TASK_MARK_MASK == {TASK_MASK} && TASK_MARK_TAIL == {TAIL_MARK});
static_assert(task_mark_id(0) == {TASK_BASE} && task_mark_id({TASK_MASK}) == {TASK_BASE + TASK_MASK});
static_assert(task_mark_id({TASK_MASK + 1}) == task_mark_id(0));
static_assert(!core_task_marks_enabled(0));
static_assert(core_task_marks_enabled(SIMPLER_DFX_FLAG_CORE_SWIMLANE));
static_assert(!core_task_marks_enabled(SIMPLER_DFX_FLAG_CHIP_SWIMLANE));
static_assert(core_task_marks_enabled(SIMPLER_DFX_FLAG_CORE_SWIMLANE | SIMPLER_DFX_FLAG_CHIP_SWIMLANE));
"""
    subprocess.run(
        [compiler, "-std=c++17", "-fsyntax-only", "-x", "c++", f"-I{root / 'src/a5/platform/include'}", "-"],
        input=contract,
        text=True,
        check=True,
    )


def _joint_capture(tmp_path, metadata, words, ids):
    execution = tmp_path / "execution_42"
    capture = execution / "core_swimlane/core_swimlane.bin"
    capture.parent.mkdir(parents=True)
    raw = struct.pack(f"<{len(words)}I", *words)
    metadata["cores"][0].update(worker_id=0, task_marks=True, raw_bytes=len(raw))
    write_capture(capture, raw, metadata)
    rows = [[0, 2**60 + i, reg, i * 10, i * 10 + 5, 0] for i, reg in enumerate(ids, 1)]
    chip = {
        "metadata": {
            "runtime": "tensormap_and_ringbuffer",
            "core_types": ["aic", "aiv"],
            "collection": {
                "verdict": "published",
                "execution_end": {"sequence": 42, "recording_key": 23, "status": 0, "dropped_records": 0},
            },
        },
        "aicore_tasks": [[1, 7, 1, 1, 5, 0], *reversed(rows)],
    }
    chip_path = execution / "chip_swimlane_records.json"
    chip_path.write_text(json.dumps(chip))
    return capture, chip_path


@pytest.mark.parametrize("source", ["core_swimlane.bin", "."])
def test_records_cli_joins_from_capture_directory(tmp_path, capture_metadata, decoder_library, monkeypatch, source):
    capture, _ = _joint_capture(tmp_path, capture_metadata, [0x08010001, 0x08010003], [1])
    monkeypatch.chdir(capture.parent)
    core_swimlane.main(["convert", source, "--records", "--decoder-library", str(decoder_library)])
    doc = json.loads(Path("records/ide_core_107.swimlane.json").read_bytes())
    assert doc["metadata"]["task_match"] == {"status": "complete", "expected": 1, "matched": 1}
    assert doc["segments"][0]["events"]["task_intervals"] == [["0", "3", 1, str(2**60 + 1)]]


@pytest.mark.parametrize("anchored_suffix", [False, True])
def test_hidden_task_marks_keep_relative_clock(tmp_path, capture_metadata, decoder_library, raw_data, anchored_suffix):
    words = [0x08010001, 0x08010003]
    if anchored_suffix:
        words.extend(struct.unpack("<8I", raw_data))
    capture, _ = _joint_capture(tmp_path, capture_metadata, words, [1])
    output = tmp_path / "trace.json"
    output.write_bytes(b"existing trace")
    core_swimlane.main(["convert", str(capture), "-o", str(output), "--decoder-library", str(decoder_library)])
    if anchored_suffix:
        assert json.loads(output.read_bytes())["metadata"]["clock_domain"] == "device_syscnt"
    else:
        assert output.read_bytes() == b"existing trace"
    [relative_path] = tmp_path.glob("trace.relative-*/perfetto_core_107.json")
    relative = json.loads(relative_path.read_bytes())
    assert relative["metadata"]["clock_domain"] == "core_relative"
    assert all(event["ph"] != "i" for event in relative["traceEvents"])

    _core_swimlane_convert.convert(capture, None, decoder_library)
    name = "perfetto_core_107.relative.json" if anchored_suffix else "perfetto_core_107.json"
    assert json.loads((capture.parent / "perfetto" / name).read_bytes()) == relative


def test_calendar_rejects_only_workers_with_conflicting_bindings(tmp_path, capture_metadata, decoder_library):
    capture, path = _joint_capture(tmp_path, capture_metadata, [0x08010001, 0x08010003], [1])
    [core] = capture_metadata["cores"]
    capture_metadata["cores"] = [dict(core, worker_id=i, physical_core_id=9 + i) for i in range(3)]
    write_capture(capture, capture.read_bytes()[:8] * 3, capture_metadata)
    chip = json.loads(path.read_bytes())
    chip["metadata"].update(runtime="host_build_graph", scheduler_model="calendar", core_types=["aic"] * 3)
    chip["aicore_tasks"] = [[i, 77 + i, 1, 10, 15, 0, 0, 1] for i in range(3)]
    chip["scheduler_records"] = {
        "streams": [
            {"worker_id": i, "core_type": "aic", "physical_core_id": physical} for i, physical in enumerate((10, 9, 11))
        ]
    }
    path.write_text(json.dumps(chip))
    directory = tmp_path / "records"
    _core_swimlane_convert.export_records(capture, directory, decoder_library)
    for physical in (9, 10):
        doc = json.loads((directory / f"ide_core_{physical}.swimlane.json").read_bytes())
        assert doc["metadata"]["task_match"]["status"] == "unavailable"
        events = doc["segments"][0]["events"]
        assert events["local_task_intervals"] == [["0", "3", 1]]
        assert "task_intervals" not in events
    doc = json.loads((directory / "ide_core_11.swimlane.json").read_bytes())
    assert doc["metadata"]["task_match"]["status"] == "complete"
    assert doc["segments"][0]["events"]["task_intervals"] == [["0", "3", 1, "79"]]


@pytest.mark.parametrize("issue", [None, "model", "short_row", "invalid_block", "tmr"])
def test_calendar_join_distinguishes_blocks_of_one_task(tmp_path, capture_metadata, decoder_library, issue):
    words = [0x08010001, 0x08010002, 0x08020001, 0x08020002]
    capture, path = _joint_capture(tmp_path, capture_metadata, words, [1, 2])
    chip = json.loads(path.read_bytes())
    chip["metadata"].update(runtime="host_build_graph", scheduler_model="calendar")
    token = 2**61 + 7
    chip["aicore_tasks"] = [
        [0, token, 2, 20, 25, 0, 2, 3],
        [1, token, 1, 10, 15, 0, 1, 3],
        [0, token, 1, 10, 15, 0, 0, 3],
    ]
    if issue == "model":
        del chip["metadata"]["scheduler_model"]
    elif issue == "short_row":
        del chip["aicore_tasks"][0][6:]
    elif issue == "invalid_block":
        chip["aicore_tasks"][0][-1] = 2
    elif issue == "tmr":
        del chip["metadata"]["scheduler_model"]
        chip["metadata"]["runtime"] = "tensormap_and_ringbuffer"
    path.write_text(json.dumps(chip))
    directory = tmp_path / "records"
    _core_swimlane_convert.export_records(capture, directory, decoder_library)
    doc = json.loads((directory / "ide_core_107.swimlane.json").read_bytes())
    events = doc["segments"][0]["events"]
    if issue:
        assert doc["metadata"]["task_match"]["status"] == "unavailable"
        assert "task_intervals" not in events and len(events["marks"]) == 4
    else:
        assert doc["metadata"]["task_match"] == {"status": "complete", "expected": 2, "matched": 2}
        assert [row[2:] for row in events["task_intervals"]] == [[1, str(token)], [2, str(token)]]


def test_joined_task_markers_recover_after_missing_boundary(tmp_path, capture_metadata, decoder_library):
    # The second call lost one boundary. PIPE_MTE2 and non-reserved scalar marks are user data.
    words = [0x0BFF0001, 0x48010001, 0x00010001, 0x0BFF0002, 0x08000001, 0x08010002, 0x08010003, 0x0F000001]
    capture, _ = _joint_capture(tmp_path, capture_metadata, words, [1023, 1024, 1025])
    _core_swimlane_convert.convert(capture, None, decoder_library)
    doc = json.loads((capture.parent / "records/ide_core_107.swimlane.json").read_bytes())
    [segment] = doc["segments"]
    assert segment["events"]["task_intervals"] == [
        ["0", "4", 1023, str(2**60 + 1)],
        ["7", "10", 1025, str(2**60 + 3)],
    ]
    assert doc["metadata"]["task_match"] == {"status": "partial", "expected": 3, "matched": 2}
    assert segment["events"]["marks"][1:3] == [[4, "1", 2049], [0, "2", 1]]
    assert all(m[2] != 3840 for m in segment["events"]["marks"])
    trace = json.loads((capture.parent / "perfetto/perfetto_core_107.json").read_bytes())
    stamps = [e["args"] for e in trace["traceEvents"] if e["ph"] == "i"]
    assert [(s["pipe"], s["mark_id"]) for s in stamps] == [("MTE2", 2049), ("SCALAR", 1)]


@pytest.mark.parametrize("offline", [False, True])
def test_perfetto_groups_whole_pipe_slices_by_local_task(tmp_path, capture_metadata, decoder_library, offline):
    # SCALAR spans both tasks. VECTOR and CUBE finish inside the first, then VECTOR runs in the second.
    words = [
        0xF0000001,
        0xF0010001,
        0x08010002,
        0xF0070002,
        0xF0010003,
        0x08010002,
        0x08020001,
        0xF0030001,
        0xF0010002,
        0x08020001,
        0xF0000001,
        0x0F000001,
    ]
    if offline:
        words = [0xE0000000] * 4 + words
    capture, chip = _joint_capture(tmp_path, capture_metadata, words, [1, 2])
    output = tmp_path / "trace.json" if offline else None
    if not offline:
        chip.unlink()
    _core_swimlane_convert.convert(capture, output, decoder_library)
    path = output or capture.parent / "perfetto/perfetto_core_107.json"
    events = json.loads(path.read_bytes())["traceEvents"]
    assert not any(e["ph"] == "i" or e["args"].get("name") == "mark_stamp" for e in events)
    slices = [e for e in events if e["ph"] == "X"]
    assert len(slices) == 4
    scalar, first, second, third = sorted(slices, key=lambda e: (e["ts"], e["tid"]))
    assert scalar["name"] == "SCALAR" and scalar["dur"] == pytest.approx(15 / 1500)
    assert "dispatch_low10" not in scalar["args"]
    assert first["name"] == second["name"] == "Task 1 [A]"
    assert third["name"] == "Task 2 [B]"
    assert [e["args"]["pipe"] for e in (first, second, third)] == ["VECTOR", "CUBE", "VECTOR"]
    assert [e["args"]["dispatch_low10"] for e in (first, second, third)] == [1, 1, 2]
    assert {e["args"]["name"] for e in events if e["name"] == "thread_name"} == {"SCALAR", "VECTOR", "CUBE"}


@pytest.mark.parametrize(
    "gap", [[], [0x70000005, 0x08010001], [0x08010001, 0x08010001], [0xE0000000] * 4 + [0x08010001]]
)
def test_perfetto_skips_incomplete_pairs_and_recovers_at_next_stamp(tmp_path, capture_metadata, decoder_library, gap):
    stamp = [0xE0000000] * 4
    busy = [0xF0020001, 0xF0000002]
    words = [*stamp, 0xF0000001, 0x08010001, *busy, *gap, *stamp, 0xF0000001, 0x08000001, *busy, 0x08000001]
    capture, _ = _joint_capture(tmp_path, capture_metadata, words, [1, 1024])
    _core_swimlane_convert.convert(capture, None, decoder_library)
    trace = json.loads((capture.parent / "perfetto/perfetto_core_107.json").read_bytes())
    first, second = [e for e in trace["traceEvents"] if e["ph"] == "X"]
    assert first["name"] == "VECTOR" and second["args"]["dispatch_low10"] == 0
    assert not any(e["ph"] == "i" for e in trace["traceEvents"])


def test_perfetto_preserves_reserved_numbers_without_task_marks(tmp_path, capture_metadata, decoder_library):
    capture, _ = _joint_capture(tmp_path, capture_metadata, [0x08010001, 0x08010003, 0x0F000001], [])
    capture_metadata["cores"][0]["task_marks"] = False
    write_capture(capture, capture.read_bytes()[:12], capture_metadata)
    _core_swimlane_convert.convert(capture, None, decoder_library)
    trace = json.loads((capture.parent / "perfetto/perfetto_core_107.json").read_bytes())
    assert [e["args"]["mark_id"] for e in trace["traceEvents"] if e["ph"] == "i"] == [2049, 2049, 3840]


@pytest.mark.parametrize(
    ("words", "ids", "matched", "status"),
    [
        # Low scalar IDs belong to user kernels, including the task's own low ID.
        ([0x08010001, 0x00010001, 0x00010001, 0x08010001], [1], [1], "complete"),
        ([0x00010001, 0x00010001], [1], [], "unmatched"),
        ([0x08010001, 0x08020001], [1], [], "conflict"),
        # A whole call is missing. The next low ID wraps and repeats.
        ([0x08010001] * 2 + [0x08010002] * 2, [1, 1024, 1025], [1, 1025], "partial"),
        # With only one pair the two candidate calls are indistinguishable.
        ([0x08010001] * 2, [1, 1024, 1025], [], "unmatched"),
        # A surplus boundary cannot be explained by loss.
        ([0x08010001] * 3, [1], [], "conflict"),
        # Neither the same low ID nor an identical anchor can bridge a segment boundary.
        ([0x08010001] + [0xE0000000] * 4 + [0x08010001, 0x08020001, 0x08020001], [1, 2], [2], "partial"),
        # Duplicate full IDs are invalid even when their low bits match exactly.
        ([0x08010001] * 4, [1, 1], [], "conflict"),
    ],
)
def test_record_task_intervals_require_unique_same_segment_pairs(
    tmp_path, capture_metadata, decoder_library, words, ids, matched, status
):
    capture, _ = _joint_capture(tmp_path, capture_metadata, words, ids)
    directory = tmp_path / "records"
    assert _core_swimlane_convert.export_records(capture, directory, decoder_library) == 1
    record = json.loads((directory / "ide_core_107.swimlane.json").read_bytes())
    assert record["metadata"]["task_match"] == {"status": status, "expected": len(ids), "matched": len(matched)}
    assert [r[2] for s in record["segments"] for r in s["events"].get("task_intervals", [])] == matched


def test_core_only_intervals_keep_low_bits_and_recover_after_loss(tmp_path, capture_metadata, decoder_library, caplog):
    # Two complete pairs across wrap, a lost boundary, then another intact call.
    words = [
        0x0BFF0001,
        0x00010001,
        0x48010001,
        0x0BFF0001,
        0x08000001,
        0x08000001,
        0x08010001,
        0x08020001,
        0x08020001,
        0x0F000001,
    ]
    capture, chip = _joint_capture(tmp_path, capture_metadata, words, [])
    chip.unlink()
    _core_swimlane_convert.convert(capture, None, decoder_library)
    assert "Skipping Core task association" not in caplog.text
    doc = json.loads((capture.parent / "records/ide_core_107.swimlane.json").read_bytes())
    [segment] = doc["segments"]
    events = segment["events"]
    assert events["local_task_intervals"] == [["0", "3", 1023], ["4", "5", 0], ["7", "8", 2]]
    assert "task_intervals" not in events
    assert doc["metadata"]["task_match"]["status"] == "unavailable"
    assert events["marks"][1:3] == [[0, "1", 1], [4, "2", 2049]]
    assert all(mark[2] != TAIL_MARK for mark in events["marks"])


@pytest.mark.parametrize(
    "words",
    [
        [0x08010001, 0x08010001, 0x08010001],
        [0x08010001, 0x08010000],
        [0x08010001] + [0xE0000000] * 4 + [0x08010001],
    ],
)
def test_core_only_rejects_ambiguous_or_split_pairs(tmp_path, capture_metadata, decoder_library, words):
    capture, chip = _joint_capture(tmp_path, capture_metadata, words, [])
    chip.unlink()
    directory = tmp_path / "records"
    _core_swimlane_convert.export_records(capture, directory, decoder_library)
    doc = json.loads((directory / "ide_core_107.swimlane.json").read_bytes())
    assert doc["segments"] and all(not s["events"]["local_task_intervals"] for s in doc["segments"])


@pytest.mark.parametrize(
    "issue",
    [
        "unmarked",
        "missing",
        "corrupt",
        "sequence",
        "bool_sequence",
        "recording_key",
        "core",
        "loss",
        "inverted",
        "zero_start",
        "negative_receive",
        "late_receive",
        "reg",
    ],
)
def test_unverified_task_join_keeps_native_marks(tmp_path, capture_metadata, decoder_library, issue):
    capture, path = _joint_capture(tmp_path, capture_metadata, [0x08010001, 0x08010003, 0x0F000001], [1])
    data = json.loads(path.read_bytes())
    end = data["metadata"]["collection"]["execution_end"]
    if issue == "unmarked":
        capture_metadata["cores"][0]["task_marks"] = False
        write_capture(capture, capture.read_bytes()[:12], capture_metadata)
    elif issue == "missing":
        path.unlink()
    elif issue == "corrupt":
        path.write_bytes(b"{")
    else:
        if issue == "core":
            data["metadata"]["core_types"][0] = "aiv"
        elif issue == "loss":
            end["dropped_records"] = 1
        elif issue == "inverted":
            data["aicore_tasks"][-1][4] = 1
        elif issue == "bool_sequence":
            end["sequence"] = True
            capture_metadata["execution_sequence"] = 1
            write_capture(capture, capture.read_bytes()[:12], capture_metadata)
        elif issue == "zero_start":
            data["aicore_tasks"][-1] = [0, 77, 1, 0, 5, 0]
        elif issue in ("negative_receive", "late_receive"):
            data["aicore_tasks"][-1][5] = -1 if issue == "negative_receive" else 10
        elif issue == "reg":
            data["aicore_tasks"][-1][2] += 2**32
        else:
            end[issue] += 1
        path.write_text(json.dumps(data))
    directory = tmp_path / "records"
    _core_swimlane_convert.export_records(capture, directory, decoder_library)
    record = json.loads((directory / "ide_core_107.swimlane.json").read_bytes())
    if issue == "unmarked":
        assert "task_match" not in record["metadata"]
    else:
        assert record["metadata"]["task_match"] == {"status": "unavailable", "expected": None, "matched": 0}
    [segment] = record["segments"]
    assert "task_intervals" not in segment["events"]
    if issue == "unmarked":
        assert "local_task_intervals" not in segment["events"]
    assert [mark[2] for mark in segment["events"]["marks"]] == (
        [2049, 2049, 3840] if issue == "unmarked" else [2049, 2049]
    )


@pytest.mark.parametrize("calendar", [False, True], ids=["tmr", "hbg"])
def test_task_intervals_resynchronize_across_32_byte_loss_at_wrap(
    tmp_path, capture_metadata, decoder_library, calendar
):
    ids = range(1, 1027)
    # A 4B MARK and three STATEs per side. Drop a 32B block containing the end
    # of task 1023 and the start of task 1024. Task 1025 repeats task 1's ID.
    words = [0xF0000001] * 4
    for reg in ids:
        words.extend([((0x800 | (reg & 1023)) << 16) | 1, 0xF0000001, 0xF0000001, 0xF0000001] * 2)
    del words[1023 * 8 : 1024 * 8]
    capture, path = _joint_capture(tmp_path, capture_metadata, words, ids)
    if calendar:
        chip = json.loads(path.read_bytes())
        chip["metadata"].update(runtime="host_build_graph", scheduler_model="calendar")
        for row in chip["aicore_tasks"]:
            row.extend([row[2] - 1, len(ids)])
        path.write_text(json.dumps(chip))
    directory = tmp_path / "records"
    _core_swimlane_convert.export_records(capture, directory, decoder_library)
    record = json.loads((directory / "ide_core_107.swimlane.json").read_bytes())
    [segment] = record["segments"]
    intervals = segment["events"]["task_intervals"]
    assert [(reg, token) for _, _, reg, token in intervals] == [
        (reg, str(2**60 + reg)) for reg in ids if reg not in (1023, 1024)
    ]
