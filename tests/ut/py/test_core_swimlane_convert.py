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
from simpler_setup.tools._core_swimlane_convert import read_capture_metadata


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
    assert not capture.with_suffix(".json").exists()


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
                outputs.append((path / "core_107.json", sequence))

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
    for output, sequence in outputs:
        assert json.loads(output.read_bytes())["metadata"]["execution_sequence"] == sequence
        assert stat.S_IMODE(output.stat().st_mode) == 0o600


def test_render_conflict_retries_only_missing_files(raw_data, capture_metadata, decoder_library, tmp_path):
    prefix = tmp_path
    directory = prefix / "recording_0/execution_42/core_swimlane"
    directory.mkdir(parents=True)
    capture = directory / "core_swimlane.bin"
    core = capture_metadata["cores"][0]
    capture_metadata["cores"] = [dict(core, physical_core_id=i) for i in (1, 2, 3)]
    write_capture(capture, raw_data * 3, capture_metadata)
    original = capture.read_bytes()
    conflict = directory / "core_2.json"
    conflict.write_text("keep")
    unrelated = directory / "core_999.json"
    unrelated.write_text("keep")
    with pytest.raises(ValueError, match="already in use"):
        _core_swimlane_convert.convert(capture, None, decoder_library)
    assert conflict.read_text() == "keep"
    other = [directory / name for name in ("core_1.json", "core_3.json")]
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

    output = capture.parent / "core_swimlane.json"
    trace = json.loads(output.read_text())
    assert trace["metadata"]["format"] == "simpler_a5_core_swimlane_v2"
    assert trace["metadata"]["execution_sequence"] == 42
    assert trace["metadata"]["capture_complete"] is True
    assert trace["metadata"]["clock_domain"] == "device_syscnt"
    [interval] = trace["traceEvents"]
    assert interval["name"] == "SCALAR"
    assert interval["args"]["physical_core_id"] == 107
    assert interval["ts"] == pytest.approx(1 + 10 / 1500)
    assert interval["dur"] == pytest.approx(5 / 1500)
    assert sorted(capture.parent.iterdir()) == [capture, output]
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

    assert not capture.with_suffix(".json").exists()
    [relative_dir] = capture.parent.glob("core_swimlane.relative-*")
    assert str(relative_dir) in capsys.readouterr().out
    assert {path.name for path in relative_dir.iterdir()} == {"core_107.json", "core_2.json"}
    for core_id, core_type, cycles_per_us in ((107, "AIC", 1500), (2, "AIV", 1200)):
        trace = json.loads((relative_dir / f"core_{core_id}.json").read_text())
        assert trace["metadata"]["clock_domain"] == "core_relative"
        assert trace["metadata"]["physical_core_id"] == core_id
        assert trace["metadata"]["core_type"] == core_type
        [process] = [event for event in trace["traceEvents"] if event["name"] == "process_name"]
        assert process["args"]["name"] == f"A5 {core_type} {core_id} (core_relative)"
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
    if anchored_busy:
        [interval] = trace["traceEvents"]
        assert interval["name"] == "SCALAR"
        assert interval["ts"] == pytest.approx(10 / 1500)
        assert interval["args"]["block_id"] == 0
    else:
        assert trace["traceEvents"] == []
    [relative_dir] = output.parent.glob("trace.relative-*")
    relative_trace = json.loads((relative_dir / "core_107.json").read_text())
    assert relative_trace["metadata"]["clock_domain"] == "core_relative"
    [relative_interval] = [event for event in relative_trace["traceEvents"] if event["ph"] == "X"]
    assert relative_interval["name"] == "VECTOR"
    assert relative_interval["ts"] == pytest.approx(5 / 1500)
    assert relative_interval["dur"] == pytest.approx(5 / 1500)

    _core_swimlane_convert.convert(capture, None, decoder_library)
    auto = json.loads((capture.parent / "core_107.json").read_text())
    assert [e for e in auto["traceEvents"] if e["ph"] == "X"] == trace["traceEvents"]
    assert json.loads((capture.parent / "core_107.relative.json").read_text()) == relative_trace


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
    assert [interval["args"]["physical_core_id"] for interval in trace["traceEvents"]] == [107, 2]
    assert trace["traceEvents"][1]["ts"] == pytest.approx(2 + 10 / 1200)


def test_core_swimlane_convert_rolls_back_relative_outputs_if_anchored_publication_fails(
    capture, raw_data, capture_metadata, decoder_library
):
    mixed = struct.pack("<2I", 0xF0020005, 0xF0000005) + raw_data
    capture_metadata["cores"][0]["raw_bytes"] = len(mixed)
    write_capture(capture, mixed, capture_metadata)
    output = capture.with_suffix(".json")
    output.mkdir()

    with pytest.raises(SystemExit) as error:
        core_swimlane.main(["convert", str(capture), "--decoder-library", str(decoder_library)])

    assert error.value.code == 1
    assert sorted(capture.parent.iterdir()) == [capture, output]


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
    assert not capture.with_suffix(".json").exists()


def test_core_swimlane_convert_preserves_native_decode_status(capture, raw_data, capture_metadata, decoder_library):
    malformed = raw_data + b"\xff"
    capture_metadata["cores"][0]["raw_bytes"] = len(malformed)
    write_capture(capture, malformed, capture_metadata)
    core_swimlane.main(["convert", str(capture), "--decoder-library", str(decoder_library)])

    trace = json.loads((capture.parent / "core_swimlane.json").read_text())
    assert trace["metadata"]["capture_complete"] is False
    assert trace["metadata"]["raw_transport_complete"] is True
    assert trace["metadata"]["decode_complete"] is False
    [interval] = trace["traceEvents"]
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

    [trace_file] = capture.parent.glob("core_swimlane.relative-*/core_107.json")
    trace = json.loads(trace_file.read_text())
    assert trace["metadata"]["clock_domain"] == "core_relative"
    assert trace["metadata"]["capture_complete"]
    [stamp] = [e for e in trace["traceEvents"] if e["ph"] != "M"]
    [track] = [e for e in trace["traceEvents"] if e["name"] == "thread_name"]
    assert track["tid"] == stamp["tid"]
    assert track["args"]["name"] == "mark_stamp"
    assert (stamp["name"], stamp["ts"], stamp["args"]["pipe"]) == (str(mark_id), 0, "MTE2")
