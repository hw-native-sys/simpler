# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
import json
import os
import shutil
import stat
import struct
import subprocess
from contextlib import nullcontext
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
            str(root / "src/a5/platform/shared/host/l0_trace_records.cpp"),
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
        "run_epoch": 42,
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
    # Match the collector's publication contract, including when an epoch is reused.
    stage = path.with_suffix(".tmp")
    stage.write_bytes(raw + encoded + struct.pack("<Q8s", len(encoded), b"CSWIM001"))
    stage.replace(path)


@pytest.fixture
def capture(tmp_path, raw_data, capture_metadata):
    path = tmp_path / "core_swimlane.bin"
    write_capture(path, raw_data, capture_metadata)
    return path


@pytest.mark.parametrize("retained", [False, True])
def test_worker_renders_only_new_captures_in_their_dfx_prefix(
    tmp_path, raw_data, capture_metadata, decoder_library, monkeypatch, retained
):
    from simpler.worker import RunHandle, Worker  # noqa: PLC0415 -- offline tests also run without the Worker binding

    worker = Worker(level=2, device_id=0, platform="a5", collect_across_runs=retained)
    worker._core_swimlane_library = decoder_library
    monkeypatch.setattr(worker, "_operation_lease", lambda _: nullcontext())
    monkeypatch.setattr(worker, "_teardown_delegated_fatal_if_safe", lambda *_: None)
    monkeypatch.setattr(worker, "_close_impl", lambda: SimpleNamespace(error=None))
    prefix = tmp_path / "rank0/d1" if retained else tmp_path
    directory = prefix / "core_swimlane/raw/run_9"
    directory.mkdir(parents=True)
    chip = prefix / ("swimlane-3/records_e9.json" if retained else "chip_swimlane_records.json")
    chip.parent.mkdir(exist_ok=True)
    chip.write_text("chip records")
    stale = directory.parent / "run_8/core_swimlane.bin"
    stale.parent.mkdir()
    write_capture(stale, raw_data, dict(capture_metadata, run_epoch=8))
    capture_metadata["run_epoch"] = 9
    capture = directory / "core_swimlane.bin"
    output = directory / "core_107.json"
    config = SimpleNamespace(enable_core_swimlane=True, output_prefix=str(tmp_path))

    def submit(*_args):
        if not retained:
            write_capture(capture, raw_data, capture_metadata)
        return RunHandle._completed(worker)

    monkeypatch.setattr(worker, "_submit_locked", submit)
    worker.run(None, config=config)
    if retained:
        assert not output.exists()
        write_capture(capture, raw_data, capture_metadata)
    else:
        assert output.is_file()
    worker.close()
    assert json.loads(output.read_bytes())["metadata"]["physical_core_id"] == 107
    assert set(directory.iterdir()) == {capture, output}
    assert list(stale.parent.iterdir()) == [stale]
    assert chip.read_text() == "chip records"


def test_internal_drain_leaves_rendering_to_public_wait(tmp_path, monkeypatch):
    from simpler.worker import RunHandle, Worker  # noqa: PLC0415

    worker = Worker(level=3, device_ids=[0], platform="a5")
    handle = RunHandle._completed(worker)
    handle._resources.core_swimlane_prefixes = (tmp_path,)
    rendered = []
    monkeypatch.setattr(worker, "_render_core_swimlanes", rendered.append)
    handle._wait_for_serialization()
    handle._wait_for_handoff()
    handle.wait(timeout=0)
    assert rendered == []
    handle.wait()
    assert rendered == [tmp_path]


@pytest.mark.parametrize("group", [False, True])
def test_local_chip_dispatch_tracks_its_own_output_prefix(tmp_path, decoder_library, monkeypatch, group):
    from unittest.mock import MagicMock  # noqa: PLC0415

    import simpler.orchestrator as orch  # noqa: PLC0415
    from simpler.task_interface import CallConfig, TaskArgs  # noqa: PLC0415
    from simpler.worker import Worker, _RunResources  # noqa: PLC0415

    worker = Worker(level=3, device_ids=[0], platform="a5")
    worker._chip_shms = [object()]
    worker._core_swimlane_library = decoder_library
    resources = _RunResources()
    worker._building_run_resources = resources
    monkeypatch.setattr(orch, "_require_handle", lambda *_args, **_kw: (b"d" * 32, "NEXT_LEVEL", "LOCAL_CHIP", (0,)))
    monkeypatch.setattr(worker, "_prepare_ccu_submission", lambda _handle, _workers, args, **_kw: args)
    orchestrator = orch.Orchestrator(MagicMock(), worker)
    config = CallConfig()
    config.enable_core_swimlane = True
    config.output_prefix = str(tmp_path)
    if group:
        orchestrator.submit_next_level_group(object(), [TaskArgs()], config, workers=[0])
    else:
        orchestrator.submit_next_level(object(), TaskArgs(), config, worker=0)
    assert resources.core_swimlane_prefixes == (tmp_path,)


def test_reused_output_prefix_replaces_only_generated_traces(tmp_path, capture_metadata, raw_data, decoder_library):
    capture = tmp_path / "core_swimlane/raw/run_42/core_swimlane.bin"
    capture.parent.mkdir(parents=True)
    core = capture_metadata["cores"][0]
    capture_metadata["cores"].append(dict(core, physical_core_id=3))
    write_capture(capture, raw_data * 2, capture_metadata)
    original = capture.read_bytes()
    versions = {}
    _core_swimlane_convert.render_new_captures(tmp_path, versions, decoder_library)
    assert capture.read_bytes() == original
    output = capture.parent
    assert {p.name for p in output.iterdir()} == {"core_swimlane.bin", "core_3.json", "core_107.json"}
    capture_metadata["cores"].pop()
    write_capture(capture, raw_data, capture_metadata)
    _core_swimlane_convert.render_new_captures(tmp_path, versions, decoder_library)
    assert {p.name for p in output.iterdir()} == {"core_swimlane.bin", "core_107.json"}
    other = output.parent / "run_43/core_swimlane.bin"
    other.parent.mkdir()
    write_capture(other, raw_data, dict(capture_metadata, run_epoch=43))
    before = (output / "core_107.json").stat()
    _core_swimlane_convert.render_new_captures(tmp_path, versions, decoder_library)
    assert (output / "core_107.json").stat().st_ino == before.st_ino
    assert (other.parent / "core_107.json").is_file()
    (output / "notes.txt").write_text("keep")
    write_capture(capture, raw_data, capture_metadata)
    _core_swimlane_convert.render_new_captures(tmp_path, versions, decoder_library)
    assert (output / "notes.txt").read_text() == "keep"


@pytest.mark.parametrize("replace_existing", [False, True])
def test_single_trace_is_private(capture, decoder_library, replace_existing):
    output = capture.with_suffix(".json")
    if replace_existing:
        output.write_text("previous result")
        output.chmod(0o600)
    previous_umask = os.umask(0o022)
    try:
        core_swimlane.main(["convert", str(capture), "--decoder-library", str(decoder_library)])
    finally:
        os.umask(previous_umask)
    assert stat.S_IMODE(output.stat().st_mode) == 0o600
    assert json.loads(output.read_text())["traceEvents"]


def test_core_swimlane_convert_reads_raw_capture(capture, decoder_library):
    published = capture.read_bytes()
    core_swimlane.main(["convert", str(capture.parent), "--decoder-library", str(decoder_library)])

    output = capture.parent / "core_swimlane.json"
    trace = json.loads(output.read_text())
    assert trace["metadata"]["format"] == "simpler_a5_core_swimlane_v1"
    assert trace["metadata"]["run_epoch"] == 42
    assert trace["metadata"]["capture_complete"] is True
    assert trace["metadata"]["clock_domain"] == "device_syscnt"
    [interval] = [event for event in trace["traceEvents"] if event["ph"] == "X"]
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
    [relative_dir] = capture.parent.glob("core_swimlane.cores-*")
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

    [directory] = output.parent.glob("trace.cores-*")
    trace = json.loads((directory / "core_107.json").read_text())
    assert trace["metadata"]["clock_domain"] == "device_syscnt"
    assert trace["metadata"]["decode_complete"] is True
    if anchored_busy:
        [interval] = [event for event in trace["traceEvents"] if event["ph"] == "X"]
        assert interval["name"] == "SCALAR"
        assert interval["ts"] == pytest.approx(10 / 1500)
        assert interval["args"]["block_id"] == 0
    else:
        assert not any(event["ph"] == "X" for event in trace["traceEvents"])
    relative_trace = json.loads((directory / "core_107.relative.json").read_text())
    assert relative_trace["metadata"]["clock_domain"] == "core_relative"
    [relative_interval] = [event for event in relative_trace["traceEvents"] if event["ph"] == "X"]
    assert relative_interval["name"] == "VECTOR"
    assert relative_interval["ts"] == pytest.approx(5 / 1500)
    assert relative_interval["dur"] == pytest.approx(5 / 1500)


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
    core_swimlane.main(["convert", str(capture), "--decoder-library", str(decoder_library), "-o", str(output)])

    [directory] = output.parent.glob("trace.cores-*")
    assert {p.name for p in directory.iterdir()} == {"core_107.json", "core_2.json"}
    trace = json.loads((directory / "core_107.json").read_text())
    assert trace["metadata"]["capture_complete"] is False
    assert trace["metadata"]["raw_transport_complete"] is False
    assert trace["metadata"]["decode_complete"] is True
    assert trace["metadata"]["incomplete_capture_cores"] == [0]
    assert "capture incomplete" in capsys.readouterr().err
    for core, expected in [(107, 1 + 10 / 1500), (2, 2 + 10 / 1200)]:
        trace = json.loads((directory / f"core_{core}.json").read_text())
        [interval] = [event for event in trace["traceEvents"] if event["ph"] == "X"]
        assert interval["args"]["physical_core_id"] == core
        assert interval["ts"] == pytest.approx(expected)


def test_core_swimlane_convert_cleans_staging_if_publication_fails(
    capture, raw_data, capture_metadata, decoder_library
):
    write_capture(capture, raw_data, capture_metadata)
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
    assert read_capture_metadata(capture)["run_epoch"] == 42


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
    [interval] = [event for event in trace["traceEvents"] if event["ph"] == "X"]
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
            "length": encoded[:-16] + struct.pack("<Q8s", len(encoded), b"CSWIM001"),
        }
        capture.write_bytes(invalid[alteration])

    with pytest.raises(ValueError):
        read_capture_metadata(capture)


def test_metadata_reader_rejects_an_oversized_footer(capture):
    size = (1 << 20) + 1
    with capture.open("wb") as stream:
        stream.seek(size)
        stream.write(struct.pack("<Q8s", size, b"CSWIM001"))

    with pytest.raises(ValueError, match="metadata length"):
        read_capture_metadata(capture)


@pytest.mark.parametrize("mark_id", [0, 4095])
def test_single_mark_without_configuration(capture, capture_metadata, decoder_library, mark_id):
    raw = struct.pack("<I", 0x40000001 | (mark_id << 16))
    capture_metadata["cores"][0]["raw_bytes"] = len(raw)
    write_capture(capture, raw, capture_metadata)

    core_swimlane.main(["convert", str(capture), "--decoder-library", str(decoder_library)])

    trace = json.loads(capture.with_suffix(".json").read_text())
    assert trace["metadata"]["clock_domain"] == "core_relative"
    assert trace["metadata"]["capture_complete"]
    [stamp] = [e for e in trace["traceEvents"] if e["ph"] != "M"]
    [track] = [e for e in trace["traceEvents"] if e["name"] == "thread_name"]
    assert track["tid"] == stamp["tid"]
    assert track["args"]["name"] == "mark_stamp"
    assert (stamp["name"], stamp["ts"], stamp["args"]["pipe"]) == (str(mark_id), 0, "MTE2")
