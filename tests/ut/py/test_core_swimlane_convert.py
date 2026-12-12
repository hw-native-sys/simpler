# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
import json
import shutil
import struct
import subprocess
from pathlib import Path

import pytest

from simpler_setup.tools import core_swimlane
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
    assert "relative" in capsys.readouterr().out
    assert {path.name for path in relative_dir.iterdir()} == {"core_107.json", "core_2.json"}
    for core_id, cycles_per_us in ((107, 1500), (2, 1200)):
        trace = json.loads((relative_dir / f"core_{core_id}.json").read_text())
        assert trace["metadata"]["clock_domain"] == "core_relative"
        assert trace["metadata"]["physical_core_id"] == core_id
        assert trace["metadata"]["decode_complete"] is True
        assert trace["metadata"]["capture_complete"] is True
        intervals = [event for event in trace["traceEvents"] if event["ph"] == "X"]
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
