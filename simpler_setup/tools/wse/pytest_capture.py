# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Run each selected wsesim test under its own collector after pytest assigns devices."""

import json
from functools import partial
from types import SimpleNamespace

import pytest

from .memory_capture import dispatch_files
from .runner import capture_directory, case_directory, round_commands, run_capture


class _WorkloadDirectory:
    def __init__(self, config, directory):
        self.config = config
        self.directory = directory
        self.reports = []

    def pytest_runtest_logreport(self, report):
        serialized = self.config.hook.pytest_report_to_serializable(config=self.config, report=report)
        self.reports.append(serialized)

    def pytest_sessionfinish(self):
        (self.directory / ".pytest-reports.json").write_text(json.dumps(self.reports))

    @pytest.fixture
    def tmp_path(self):
        """One fresh directory for a direct Worker test and its capture."""
        return self.directory


class _ChipCapture:
    """Direct Worker tests write to tmp_path. SceneTest exports to its own case prefix."""

    @pytest.fixture
    def tmp_path(self, request):
        return case_directory(request.node.name)

    @pytest.hookimpl(hookwrapper=True)
    def pytest_pyfunc_call(self, pyfuncitem):
        outcome = yield
        output = pyfuncitem.funcargs.get("tmp_path")
        if outcome.excinfo or output is None:
            return
        from .capture_export import export_capture  # noqa: PLC0415

        level = pyfuncitem.config.getoption("--enable-chip-swimlane")
        if (output / "chip_swimlane_records.json").is_file() or any(
            dispatch_files(output, "chip_swimlane_records.json")
        ):
            export_capture(output, memory=False, sync=False, chip_level=level)
            reporter = pyfuncitem.config.pluginmanager.getplugin("terminalreporter")
            if reporter:
                reporter.write_line(f"WSE DFX: {output}")


def _load_reports(path, item):
    cfg = item.config
    reports = [cfg.hook.pytest_report_from_serializable(config=cfg, data=row) for row in json.loads(path.read_bytes())]
    path.unlink()
    executed = False
    for report in reports:
        executed |= report.when == "call"
        if report.skipped and isinstance(report.longrepr, list):
            # JUnit expects the (filename, line, message) tuple supplied by pytest.
            report.longrepr = tuple(report.longrepr)
        properties = {**dict(item.user_properties), **dict(report.user_properties)}
        if executed and "simpler_executed" in properties:
            properties["simpler_executed"] = "true"
        report.user_properties = list(properties.items())
    return reports


class _Capture:
    def __init__(self, item_command):
        self.item_command = item_command

    @pytest.hookimpl(tryfirst=True)
    def pytest_runtest_protocol(self, item):
        instance = getattr(item, "instance", None)
        if instance is not None and hasattr(instance, "_matching_cases"):
            cases = instance._matching_cases("wsesim", SimpleNamespace(config=item.config, node=item))
            if not cases:
                return None
            selectors = [f"{type(instance).__name__}::{case['name']}" for case in cases]
        elif item.get_closest_marker("platforms") or "st_platform" in getattr(item, "fixturenames", ()):
            selectors = [None]
        else:
            return None
        # Only the instrumented child sets up fixtures and executes the workload.
        # Forward its real setup/call/teardown outcomes, including skips and xfails.
        item.ihook.pytest_runtest_logstart(nodeid=item.nodeid, location=item.location)
        reports = self.capture_item(item, selectors)
        for report in reports:
            item.ihook.pytest_runtest_logreport(report=report)
        item.ihook.pytest_runtest_logfinish(nodeid=item.nodeid, location=item.location)
        return True

    def capture_item(self, item, selectors):
        cfg = item.config
        reports = []
        for selector in selectors:
            command = self.item_command(item, [selector] if selector else [])
            for output, child in round_commands(selector or item.name, command, cfg.getoption("--rounds")):
                call = pytest.CallInfo.from_call(
                    partial(
                        run_capture,
                        output,
                        child,
                        memory=cfg.getoption("--enable-memory-trace"),
                        sync=cfg.getoption("--enable-sync-trace"),
                        chip_level=cfg.getoption("--enable-chip-swimlane") or 0,
                    ),
                    when="call",
                    reraise=(KeyboardInterrupt, SystemExit),
                )
                path = output / ".pytest-reports.json"
                reports = _load_reports(path, item) if path.is_file() else []
                if any(report.failed or report.skipped for report in reports):
                    return reports
                if call.excinfo:
                    return [pytest.TestReport.from_item_and_call(item, call)]
                if not reports:
                    raise RuntimeError("instrumented pytest returned without a test report")
        return reports


def register(config, item_command):
    if config.getoption("--enable-memory-trace") or config.getoption("--enable-sync-trace"):
        directory = capture_directory()
        plugin = _WorkloadDirectory(config, directory) if directory is not None else _Capture(item_command)
    else:
        plugin = _ChipCapture()
    config.pluginmanager.register(plugin, "wse-trace-capture")
