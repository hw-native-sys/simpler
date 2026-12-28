#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import ast
import os
import shlex
import subprocess
import textwrap
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).parents[3]
HARNESS = REPO_ROOT / "tools/benchmark_rounds.sh"


def _fake_python_env(tmp_path: Path) -> tuple[dict[str, str], Path]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    invocations = tmp_path / "invocations"
    python3 = bin_dir / "python3"
    python3.write_text(
        textwrap.dedent(
            """\
            #!/usr/bin/env bash
            set -euo pipefail
            if [[ "${1:-}" == "-m" ]]; then
                columns=$(cat "$3")
                if [[ -n "${FAKE_TRACE_WARNING:-}" ]]; then echo "$FAKE_TRACE_WARNING" >&2; fi
                cat <<EOF
              Round      Host (us)   Device (us)
              ----------------------------------
              0              100.0          20.0
              Avg Host: 100.0 us  |  Avg Device: 20.0 us [1/1] $columns (1 rounds)
            EOF
                exit 0
            fi
            [[ "${SIMPLER_DEVICE_STRACE_ENABLE:-}" == 1 ]]
            printf '%s\\n' "$*" >> "$FAKE_BENCH_INVOCATIONS"
            if [[ "${SIMPLER_TMR_SERIAL_ORCH_SCHED_ENABLE:-}" == 1 ]]; then
                echo "${FAKE_SERIAL_COLUMNS:-}"
            else
                echo "${FAKE_PHASE_COLUMNS:-}"
            fi
            """
        )
    )
    python3.chmod(0o755)

    env = os.environ.copy()
    env.pop("SIMPLER_TMR_SERIAL_ORCH_SCHED_ENABLE", None)
    env["FAKE_BENCH_INVOCATIONS"] = str(invocations)
    env["PATH"] = f"{bin_dir}:{env['PATH']}"
    return env, invocations


def _run_harness_from_root(
    tmp_path: Path, repo_root: Path, *args: str
) -> tuple[subprocess.CompletedProcess[str], Path]:
    env, invocations = _fake_python_env(tmp_path)
    result = subprocess.run(  # noqa: S603 -- fixed repository script
        [str(repo_root / "tools/benchmark_rounds.sh"), *args],
        cwd=repo_root,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    return result, invocations


def _run_harness(tmp_path: Path, *args: str) -> tuple[subprocess.CompletedProcess[str], Path]:
    return _run_harness_from_root(tmp_path, REPO_ROOT, *args)


def _invoked_cases(invocations: Path) -> list[tuple[str, str, str]]:
    result = []
    for line in invocations.read_text().splitlines():
        args = shlex.split(line)
        test_file = Path(args[0])
        case_idx = args.index("--case")
        result.append((test_file.parent.parent.name, test_file.parent.name, args[case_idx + 1]))
        assert "--skip-golden" in args
        assert args[case_idx + 2 : case_idx + 4] == ["--manual", "include"]
    return result


@pytest.mark.parametrize("platform", ["a2a3", "a5"])
def test_hbg_summary_preserves_measured_phase_columns(tmp_path, monkeypatch, platform):
    monkeypatch.setenv("FAKE_PHASE_COLUMNS", "| Avg Orch: 21.7 us | Avg Sched: 8.5 us | Avg AICore: 5.5 us")
    result, _ = _run_harness(tmp_path, "--runtime", "host_build_graph", "--platform", platform, "--rounds", "1")
    assert result.returncode == 0, result.stderr
    summary = result.stdout.split("Performance Summary (host_build_graph)")[-1]
    header = next(line for line in summary.splitlines() if "Example" in line)
    assert " ".join(header.split()) == "Example Mode Host (us) Device (us) Orch (us) Sched (us) AICore (us)"
    row = next(line for line in summary.splitlines() if "alternating_matmul_add" in line)
    assert row.split()[-5:] == ["100.0", "20.0", "21.7", "8.5", "5.5"]


def test_benchmark_preserves_trace_warnings(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_TRACE_WARNING", "warning: incomplete Host Orch")
    result, _ = _run_harness(tmp_path, "--rounds", "1")
    assert result.returncode == 0
    assert "warning: incomplete Host Orch" in result.stderr


def test_serial_comparison_uses_only_captured_metrics(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_PHASE_COLUMNS", "| Avg Orch: 7.0 us | Avg Sched: 8.5 us")
    monkeypatch.setenv("FAKE_SERIAL_COLUMNS", "| Avg Sched: 10.5 us | Avg AICore: 4.2 us")
    result, _ = _run_harness(tmp_path, "--serial-orch-sched", "--rounds", "1")
    assert result.returncode == 0, result.stderr
    summary, comparison = result.stdout.split("Serial vs Parallel Delta (tensormap_and_ringbuffer)")
    summary = summary.split("Performance Summary (tensormap_and_ringbuffer)")[-1]
    cases = [line.split() for line in summary.splitlines() if "alternating_matmul_add" in line]
    assert [row[-3:] for row in cases] == [["7.0", "8.5", "-"], ["-", "10.5", "4.2"]]
    rows = [line.split() for line in comparison.splitlines() if "alternating_matmul_add" in line]
    assert [row[2] for row in rows] == ["Host", "Device", "Sched"]
    assert rows[-1][3:6] == ["8.5", "10.5", "+2.0"]


@pytest.mark.parametrize(
    ("platform", "runtime", "expected"),
    [
        (
            "a2a3",
            "tensormap_and_ringbuffer",
            [
                ("tensormap_and_ringbuffer", "alternating_matmul_add", "Case1"),
                ("tensormap_and_ringbuffer", "benchmark_bgemm", "Case0"),
                ("tensormap_and_ringbuffer", "paged_attention_unroll", "Case1"),
                ("tensormap_and_ringbuffer", "paged_attention_unroll", "Case2"),
                ("tensormap_and_ringbuffer", "paged_attention_unroll_manual_scope", "Case1"),
                ("tensormap_and_ringbuffer", "paged_attention_unroll_manual_scope", "Case2"),
                ("tensormap_and_ringbuffer", "batch_paged_attention", "Case1"),
                ("tensormap_and_ringbuffer", "sliding_window_deps", "Dense16"),
                ("tensormap_and_ringbuffer", "qwen3_14b_decode", "StressBatch16Seq3500"),
            ],
        ),
        (
            "a2a3",
            "host_build_graph",
            [
                ("host_build_graph", "alternating_matmul_add", "Case1"),
                ("host_build_graph", "benchmark_bgemm", "Case0"),
                ("host_build_graph", "paged_attention_unroll", "Case1"),
                ("host_build_graph", "paged_attention_unroll", "Case2"),
                ("host_build_graph", "paged_attention_unroll_manual_scope", "Case1"),
                ("host_build_graph", "paged_attention_unroll_manual_scope", "Case2"),
                ("host_build_graph", "batch_paged_attention", "Case1"),
                ("host_build_graph", "qwen3_14b_decode", "GraphExecutionBatch16Seq3500"),
            ],
        ),
        (
            "a5",
            "tensormap_and_ringbuffer",
            [
                ("tensormap_and_ringbuffer", "alternating_matmul_add", "Case1"),
                ("tensormap_and_ringbuffer", "benchmark_bgemm", "Case0"),
                ("tensormap_and_ringbuffer", "paged_attention_unroll", "Case1"),
                ("tensormap_and_ringbuffer", "paged_attention_unroll", "Case2"),
                ("tensormap_and_ringbuffer", "paged_attention_unroll_manual_scope", "Case1"),
                ("tensormap_and_ringbuffer", "paged_attention_unroll_manual_scope", "Case2"),
                ("tensormap_and_ringbuffer", "batch_paged_attention", "Case1"),
                ("tensormap_and_ringbuffer", "sliding_window_deps", "Dense16"),
                ("tensormap_and_ringbuffer", "qwen3_14b_decode", "StressBatch16Seq3500"),
            ],
        ),
        (
            "a5",
            "host_build_graph",
            [
                ("host_build_graph", "alternating_matmul_add", "Case1"),
                ("host_build_graph", "benchmark_bgemm", "Case0"),
                ("host_build_graph", "paged_attention_unroll", "Case1"),
                ("host_build_graph", "paged_attention_unroll", "Case2"),
                ("host_build_graph", "paged_attention_unroll_manual_scope", "Case1"),
                ("host_build_graph", "paged_attention_unroll_manual_scope", "Case2"),
                ("host_build_graph", "batch_paged_attention", "Case1"),
                ("host_build_graph", "qwen3_14b_decode", "GraphExecutionBatch16Seq3500"),
            ],
        ),
    ],
    ids=["a2a3-tmr", "a2a3-hbg", "a5-tmr", "a5-hbg"],
)
def test_arch_runtime_quadrants_route_to_independent_corpora(
    tmp_path: Path, platform: str, runtime: str, expected: list[tuple[str, str, str]]
) -> None:
    result, invocations = _run_harness(
        tmp_path,
        "--runtime",
        runtime,
        "--platform",
        platform,
        "--device",
        "7",
        "--rounds",
        "1",
    )

    assert result.returncode == 0, result.stdout + result.stderr
    invoked_cases = _invoked_cases(invocations)
    assert invoked_cases == expected
    expected_qwen_cases = {
        ("a2a3", "tensormap_and_ringbuffer"): ["StressBatch16Seq3500"],
        ("a2a3", "host_build_graph"): ["GraphExecutionBatch16Seq3500"],
        ("a5", "tensormap_and_ringbuffer"): ["StressBatch16Seq3500"],
        ("a5", "host_build_graph"): ["GraphExecutionBatch16Seq3500"],
    }
    qwen_cases = [case for _, example, case in invoked_cases if example == "qwen3_14b_decode"]
    assert qwen_cases == expected_qwen_cases[platform, runtime]
    assert all(example != "spmd_paged_attention" for _, example, _ in expected)
    assert f"Runtime: {runtime}" in result.stdout
    expected_mode = "default" if runtime == "host_build_graph" else "parallel"
    assert f"[{expected_mode}]" in result.stdout
    assert f"Performance Summary ({runtime})" in result.stdout
    assert "Host (us)" in result.stdout
    assert "Device (us)" in result.stdout
    assert "Orch (us)" not in result.stdout
    assert "Sched (us)" not in result.stdout
    assert "AICore (us)" not in result.stdout
    assert f"Benchmark complete ({runtime}): {len(expected)} passed, 0 failed" in result.stdout


@pytest.mark.parametrize(
    ("relative_path", "case_name"),
    [
        (
            "examples/a2a3/tensormap_and_ringbuffer/qwen3_14b_decode/test_qwen3_14b_decode.py",
            "StressBatch16Seq3500",
        ),
        (
            "examples/a2a3/host_build_graph/qwen3_14b_decode/test_qwen3_14b_decode.py",
            "GraphExecutionBatch16Seq3500",
        ),
        (
            "examples/a5/tensormap_and_ringbuffer/qwen3_14b_decode/test_qwen3_14b_decode.py",
            "StressBatch16Seq3500",
        ),
        (
            "examples/a5/host_build_graph/qwen3_14b_decode/test_qwen3_14b_decode.py",
            "GraphExecutionBatch16Seq3500",
        ),
    ],
)
def test_qwen_benchmark_cases_are_manual(relative_path: str, case_name: str) -> None:
    wrapper_path = REPO_ROOT / relative_path
    wrapper_tree = ast.parse(wrapper_path.read_text())
    manual_wrappers = [
        node
        for node in ast.walk(wrapper_tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and any(
            isinstance(decorator, ast.Attribute)
            and decorator.attr == "manual"
            and isinstance(decorator.value, ast.Attribute)
            and decorator.value.attr == "mark"
            and isinstance(decorator.value.value, ast.Name)
            and decorator.value.value.id == "pytest"
            for decorator in node.decorator_list
        )
    ]
    assert manual_wrappers

    # The wrapper must forward the global pytest CLI contract rather than
    # silently running the standalone driver with all defaults.
    assert any(
        keyword.arg is None
        and isinstance(keyword.value, ast.Call)
        and isinstance(keyword.value.func, ast.Name)
        and keyword.value.func.id == "standalone_pytest_options"
        for wrapper in manual_wrappers
        for call in ast.walk(wrapper)
        if isinstance(call, ast.Call)
        for keyword in call.keywords
    )

    driver_tree = ast.parse((wrapper_path.parent / "main.py").read_text())
    driver_case_names = []
    for node in ast.walk(driver_tree):
        if not isinstance(node, ast.Assign):
            continue
        target_names = {target.id for target in node.targets if isinstance(target, ast.Name)}
        if "CASES" in target_names:
            driver_case_names.extend(case["name"] for case in ast.literal_eval(node.value))
        if "CASE_NAME" in target_names:
            driver_case_names.append(ast.literal_eval(node.value))
    assert case_name in driver_case_names


def test_default_runtime_remains_tensormap_and_ringbuffer(tmp_path: Path) -> None:
    result, invocations = _run_harness(tmp_path, "--platform", "a2a3", "--device", "7", "--rounds", "1")

    assert result.returncode == 0, result.stdout + result.stderr
    invoked_cases = _invoked_cases(invocations)
    assert len(invoked_cases) == 9
    assert all(runtime == "tensormap_and_ringbuffer" for runtime, _, _ in invoked_cases)
    assert "Runtime: tensormap_and_ringbuffer" in result.stdout
    assert "[parallel]" in result.stdout
    assert "host_build_graph" not in invocations.read_text()


def test_extra_arguments_are_forwarded_to_every_benchmark(tmp_path: Path) -> None:
    result, invocations = _run_harness(
        tmp_path,
        "--runtime",
        "host_build_graph",
        "--rounds",
        "1",
        "--custom-flag",
        "custom-value",
    )

    assert result.returncode == 0, result.stdout + result.stderr
    for line in invocations.read_text().splitlines():
        assert shlex.split(line)[-2:] == ["--custom-flag", "custom-value"]


def test_host_build_graph_rejects_serial_orch_sched_before_running(tmp_path: Path) -> None:
    result, invocations = _run_harness(
        tmp_path,
        "--runtime",
        "host_build_graph",
        "--serial-orch-sched",
    )

    assert result.returncode == 1
    assert result.stdout.strip() == "ERROR: --serial-orch-sched is only supported by tensormap_and_ringbuffer."
    assert not invocations.exists()


def test_missing_workload_is_an_error_not_a_skip(tmp_path: Path) -> None:
    repo_root = tmp_path / "repo"
    tools_dir = repo_root / "tools"
    tools_dir.mkdir(parents=True)
    harness = tools_dir / "benchmark_rounds.sh"
    harness.write_text(HARNESS.read_text())
    harness.chmod(0o755)

    result, invocations = _run_harness_from_root(
        tmp_path,
        repo_root,
        "--runtime",
        "host_build_graph",
        "--platform",
        "a5",
    )

    assert result.returncode == 1
    assert "ERROR: benchmark workload 'alternating_matmul_add' not found" in result.stdout
    assert "SKIP" not in result.stdout
    assert not invocations.exists()


def test_help_lists_shared_runtime_metrics(tmp_path: Path) -> None:
    result, invocations = _run_harness(tmp_path, "--help")

    assert result.returncode == 0
    assert "tensormap_and_ringbuffer (default)" in result.stdout
    assert "host_build_graph" in result.stdout
    assert "Host, Device, Orch, Sched, AICore" in result.stdout
    assert "Effective" not in result.stdout
    assert "Calendar" not in result.stdout
    assert not invocations.exists()


def test_workload_entry_is_selected_before_auxiliary_tests(tmp_path: Path) -> None:
    env, invocations = _fake_python_env(tmp_path)
    find = tmp_path / "bin/find"
    find.write_text(
        "#!/usr/bin/env bash\n"
        'if [[ "$1" == */paged_attention_unroll ]]; then\n'
        '  echo "$1/test_softmax_prepare.py"\n'
        "else\n"
        '  exec /usr/bin/find "$@"\n'
        "fi\n"
    )
    find.chmod(0o755)
    result = subprocess.run(
        [str(HARNESS), "-r", "host_build_graph", "-n", "1"],
        cwd=REPO_ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    entries = [shlex.split(line)[0] for line in invocations.read_text().splitlines()]
    paged = [entry for entry in entries if Path(entry).parent.name == "paged_attention_unroll"]
    assert len(paged) == 2
    assert all(Path(entry).name == "test_paged_attention_unroll.py" for entry in paged)
