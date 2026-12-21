# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Tests for pinned PTO-ISA checkout resolution and build metadata."""

import fcntl
import json
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import pytest

from simpler_setup import pto_isa

PIN_A = "a" * 40
PIN_B = "b" * 40
RUNTIME_A = "a2a3/onboard/host_build_graph"
RUNTIME_B = "a2a3/onboard/tensormap_and_ringbuffer"


@pytest.fixture(autouse=True)
def _isolate_runner(monkeypatch):
    monkeypatch.delenv("RUNNER_ENVIRONMENT", raising=False)


@pytest.fixture
def isa_remote(tmp_path, monkeypatch, _isolate_runner):
    remote = tmp_path / "remote"
    remote.mkdir()
    monkeypatch.setattr(pto_isa, "_PTO_ISA_GITHUB_HTTPS", str(remote))
    monkeypatch.setattr(pto_isa, "_PTO_ISA_GITCODE_HTTPS", str(remote))
    monkeypatch.setattr(pto_isa, "_CLONE_ATTEMPTS", 1)
    monkeypatch.setenv("RUNNER_ENVIRONMENT", "self-hosted")
    monkeypatch.setenv("CI_CACHE_ROOT", str(tmp_path / "runner cache"))
    monkeypatch.setattr(pto_isa, "PROJECT_ROOT", tmp_path)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", "/dev/null")

    def git(*args):
        return subprocess.run(
            ["git", *args], cwd=remote, capture_output=True, text=True, check=True, timeout=15
        ).stdout.strip()

    git("init", "-q")
    git("config", "user.name", "Test")
    git("config", "user.email", "test@example.org")
    (remote / "include").mkdir()

    def publish(value):
        (remote / "include" / "isa.h").write_text(value)
        git("add", "include")
        git("commit", "-qm", value)
        sha = git("rev-parse", "HEAD")
        (tmp_path / "pto_isa.pin").write_text(sha)
        return sha

    return remote, publish


def test_runner_checkout_survives_pin_changes_and_offline_rollback(isa_remote, tmp_path):
    remote, publish = isa_remote
    first = publish("first")
    job = Path(pto_isa.ensure_pto_isa_root())
    assert (job / "include/isa.h").read_text() == "first"
    second = publish("second")
    assert pto_isa.get_pto_isa_head(pto_isa.ensure_pto_isa_root()) == second
    remote.rename(tmp_path / "offline")
    (job / "include/isa.h").write_text("dirty")
    assert Path(pto_isa.ensure_pto_isa_root(), "include/isa.h").read_text() == "second"
    shutil.rmtree(job)
    (tmp_path / "pto_isa.pin").write_text(first)
    assert pto_isa.get_pto_isa_head(pto_isa.ensure_pto_isa_root()) == first
    shutil.rmtree(tmp_path / "runner cache")
    assert pto_isa.prepared_pto_isa_root() == str(job)


def test_runner_cache_serializes_misses_without_blocking_hits(isa_remote, tmp_path, monkeypatch):
    remote, publish = isa_remote
    hot = publish("cached")
    pto_isa.ensure_pto_isa_root()
    cold = publish("shared")
    fetching = Event()
    resume = Event()
    git = pto_isa._run_git
    transfers = []

    def pause_transfer(args, **kwargs):
        if str(remote) in args:
            transfers.append(args)
            fetching.set()
            assert resume.wait(timeout=20)
        return git(args, **kwargs)

    monkeypatch.setattr(pto_isa, "_run_git", pause_transfer)
    jobs = [tmp_path / name / "pto-isa" for name in ("first", "second", "hit")]
    with ThreadPoolExecutor(max_workers=3) as workers:
        first = workers.submit(pto_isa._clone, jobs[0], cold, False)
        try:
            assert fetching.wait(timeout=10)
            # An independent descriptor must contend with the actual writer.
            with (tmp_path / "runner cache/simpler/pto-isa.lock").open("a") as probe:
                with pytest.raises(BlockingIOError):
                    fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
            second = workers.submit(pto_isa._clone, jobs[1], cold, False)
            hit = workers.submit(pto_isa._clone, jobs[2], hot, False)
            assert hit.result(timeout=10)
            assert pto_isa.get_pto_isa_head(str(jobs[2])) == hot
        finally:
            resume.set()
        assert first.result(timeout=10) and second.result(timeout=10)
    assert all(pto_isa.get_pto_isa_head(str(path)) == cold for path in jobs[:2])
    assert len(transfers) == 1


def test_runner_cache_unavailable_uses_normal_clone(isa_remote, tmp_path):
    _, publish = isa_remote
    pin = publish("direct")
    (tmp_path / "runner cache").write_text("cannot create a directory here")
    assert pto_isa.get_pto_isa_head(pto_isa.ensure_pto_isa_root()) == pin


def test_runner_checkout_ignores_parent_git_paths(isa_remote, monkeypatch):
    remote, publish = isa_remote
    pin = publish("original")
    job = Path(pto_isa.ensure_pto_isa_root())
    shutil.rmtree(job)
    (remote / "include/isa.h").write_text("unsaved")
    with monkeypatch.context() as patch:
        patch.setenv("GIT_DIR", str(remote / ".git"))
        patch.setenv("GIT_WORK_TREE", str(remote))
        patch.setenv("GIT_INDEX_FILE", str(remote / ".git/index"))
        assert Path(pto_isa.ensure_pto_isa_root()) == job
    assert (remote / "include/isa.h").read_text() == "unsaved"
    assert (job / "include/isa.h").read_text() == "original"
    assert pto_isa.get_pto_isa_head(str(job)) == pin


@pytest.mark.parametrize("scenario", ["miss", "damaged"])
def test_busy_runner_store_allows_fallback_without_waiting_for_repair(isa_remote, tmp_path, monkeypatch, scenario):
    _, publish = isa_remote
    pin = publish("cached")
    job = Path(pto_isa.ensure_pto_isa_root())
    shutil.rmtree(job)
    store = tmp_path / "runner cache/simpler/pto-isa.git"
    if scenario == "miss":
        pin = publish("new")
        monkeypatch.setattr(pto_isa, "_STORE_LOCK_TIMEOUT_S", 0.05)
    else:
        # The published ref bypasses the fill lock, but the fetch needs repair.
        (store / "objects" / pin[:2] / pin[2:]).unlink()
    with ThreadPoolExecutor(max_workers=1) as workers:
        with store.with_suffix(".lock").open("a") as writer:
            fcntl.flock(writer, fcntl.LOCK_EX)
            checkout = workers.submit(pto_isa.ensure_pto_isa_root).result(timeout=10)
            assert pto_isa.get_pto_isa_head(checkout) == pin
            assert not (store / "objects" / pin[:2] / pin[2:]).exists()


@pytest.mark.parametrize("damage", ["missing", "blob", "commit"])
def test_runner_object_repair_supports_next_offline_job(isa_remote, tmp_path, damage):
    remote, publish = isa_remote
    pin = publish("valid")
    job = Path(pto_isa.ensure_pto_isa_root())
    store = tmp_path / "runner cache/simpler/pto-isa.git"
    if damage == "missing":
        shutil.rmtree(store / "objects")
        (store / "objects").mkdir()
    else:
        revision = "HEAD" if damage == "commit" else "HEAD:include/isa.h"
        sha = subprocess.check_output(["git", "rev-parse", revision], cwd=job, text=True).strip()
        obj = store / "objects" / sha[:2] / sha[2:]
        obj.unlink()
        obj.write_bytes(b"damaged")

    for offline in (False, True):
        if offline:
            remote.rename(tmp_path / "offline")
        shutil.rmtree(job)
        assert pto_isa.get_pto_isa_head(pto_isa.ensure_pto_isa_root()) == pin
        assert (job / "include/isa.h").read_text() == "valid"


def test_runner_repair_publish_failure_restores_store_and_keeps_job(isa_remote, tmp_path, monkeypatch):
    _, publish = isa_remote
    pin = publish("valid")
    job = Path(pto_isa.ensure_pto_isa_root())
    store = tmp_path / "runner cache/simpler/pto-isa.git"
    original = store.stat()
    shutil.rmtree(store / "objects")
    (store / "objects").mkdir()
    shutil.rmtree(job)
    rename = Path.rename
    failed = False

    def fail_once(path, destination):
        nonlocal failed
        if destination == store and not failed:
            failed = True
            raise OSError("cannot publish replacement")
        return rename(path, destination)

    monkeypatch.setattr(Path, "rename", fail_once)
    assert pto_isa.get_pto_isa_head(pto_isa.ensure_pto_isa_root()) == pin
    assert failed and store.stat().st_ino == original.st_ino
    assert pto_isa.prepared_pto_isa_root() == str(job)


@pytest.mark.parametrize("fatal_fsck", [False, True])
def test_runner_job_error_preserves_healthy_pins(isa_remote, tmp_path, monkeypatch, fatal_fsck):
    remote, publish = isa_remote
    first = publish("first")
    job = Path(pto_isa.ensure_pto_isa_root())
    second = publish("second")
    pto_isa.ensure_pto_isa_root()
    shutil.rmtree(job)
    git = pto_isa._run_git
    failed = False

    def fail_local_fetch(args, **kwargs):
        nonlocal failed
        if "--depth=1" in args:
            failed = True
            raise OSError("cannot fetch into job checkout")
        if fatal_fsck and "fsck" in args:
            return subprocess.CompletedProcess(args, 128, "", "fatal: unable to read config file")
        return git(args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(pto_isa, "_run_git", fail_local_fetch)
        assert pto_isa.get_pto_isa_head(pto_isa.ensure_pto_isa_root()) == second
        assert failed
    remote.rename(tmp_path / "offline")
    (tmp_path / "pto_isa.pin").write_text(first)
    assert pto_isa.get_pto_isa_head(pto_isa.ensure_pto_isa_root()) == first


def test_runner_rejects_dirty_remote_fallback(isa_remote, monkeypatch):
    _, publish = isa_remote
    pin = publish("original")
    git = pto_isa._run_git
    local_fetch_failed = False

    def dirty_checkout(args, **kwargs):
        nonlocal local_fetch_failed
        if "--depth=1" in args:
            local_fetch_failed = True
            raise OSError("cannot fetch into job checkout")
        result = git(args, **kwargs)
        if "checkout" in args and result.returncode == 0:
            (kwargs["cwd"] / "include/isa.h").write_text("changed by checkout hook")
        return result

    monkeypatch.setattr(pto_isa, "_run_git", dirty_checkout)
    with pytest.raises(OSError, match="PTO-ISA not available"):
        pto_isa.ensure_pto_isa_root()
    assert local_fetch_failed
    job = pto_isa.get_pto_isa_clone_path()
    assert pto_isa.get_pto_isa_head(str(job)) == pin
    assert (job / "include/isa.h").read_text() == "changed by checkout hook"


@pytest.mark.parametrize("dirty", [False, True])
def test_takeover_requires_clean_checkout(isa_remote, monkeypatch, dirty):
    _, publish = isa_remote
    publish("original")
    clone = pto_isa._clone

    def concurrent_clone(path, commit, verbose):
        assert clone(path, commit, verbose)
        if dirty:
            (path / "include/isa.h").write_text("modified")
        return False

    monkeypatch.setattr(pto_isa, "_clone", concurrent_clone)
    if dirty:
        with pytest.raises(OSError, match="PTO-ISA not available"):
            pto_isa.ensure_pto_isa_root()
    else:
        assert pto_isa.ensure_pto_isa_root() == pto_isa.prepared_pto_isa_root()


def test_runner_default_cache_reuses_pin_but_never_substitutes_another(isa_remote, tmp_path, monkeypatch):
    remote, publish = isa_remote
    monkeypatch.delenv("CI_CACHE_ROOT")
    monkeypatch.setenv("HOME", str(tmp_path))
    publish("available")
    job = Path(pto_isa.ensure_pto_isa_root())
    remote.rename(tmp_path / "offline")
    shutil.rmtree(job)
    assert Path(pto_isa.ensure_pto_isa_root(), "include/isa.h").read_text() == "available"
    (tmp_path / "pto_isa.pin").write_text(PIN_B)
    with pytest.raises(OSError, match="PTO-ISA not available"):
        pto_isa.ensure_pto_isa_root()


def test_read_pto_isa_pin_reads_valid_pin(tmp_path):
    pin = tmp_path / "pto_isa.pin"
    pin.write_text(f"{PIN_A.upper()}\n")

    assert pto_isa.read_pto_isa_pin(pin) == PIN_A


def test_read_pto_isa_pin_rejects_missing_pin(tmp_path):
    with pytest.raises(RuntimeError, match="PTO-ISA pin not found"):
        pto_isa.read_pto_isa_pin(tmp_path / "missing.pin")


def test_read_pto_isa_pin_rejects_empty_pin(tmp_path):
    pin = tmp_path / "pto_isa.pin"
    pin.write_text("\n")

    with pytest.raises(RuntimeError, match="got an empty file"):
        pto_isa.read_pto_isa_pin(pin)


def test_read_pto_isa_pin_rejects_invalid_content(tmp_path):
    pin = tmp_path / "pto_isa.pin"
    pin.write_text("not-a-sha\n")

    with pytest.raises(RuntimeError, match="Invalid PTO-ISA pin"):
        pto_isa.read_pto_isa_pin(pin)


def test_clone_lands_on_pinned_commit(tmp_path, monkeypatch):
    target = tmp_path / "build" / "pto-isa"
    calls = []

    monkeypatch.setattr(pto_isa, "_is_git_available", lambda: True)

    def fake_run_git(args, cwd=None, timeout=30, check=False):
        calls.append(args)
        return subprocess.CompletedProcess(["git", *args], returncode=0, stdout="", stderr="")

    monkeypatch.setattr(pto_isa, "_run_git", fake_run_git)
    monkeypatch.setattr(pto_isa, "get_pto_isa_head", lambda root: PIN_A)

    assert pto_isa._clone(target, PIN_A, verbose=False)
    assert calls == [
        ["clone", "--no-checkout", "https://github.com/hw-native-sys/pto-isa.git", str(target)],
        ["checkout", "--detach", "--force", PIN_A],
    ]


def test_clone_falls_back_to_gitcode_after_three_github_pin_failures(tmp_path, monkeypatch):
    target = tmp_path / "build" / "pto-isa"
    clone_remotes = []
    land_results = iter([False, False, False, True])
    sleeps = []

    monkeypatch.setattr(pto_isa, "_is_git_available", lambda: True)
    monkeypatch.setattr(pto_isa.time, "sleep", sleeps.append)

    def fake_run_git(args, cwd=None, timeout=30, check=False):
        assert args[:2] == ["clone", "--no-checkout"]
        clone_remotes.append(args[2])
        return subprocess.CompletedProcess(["git", *args], returncode=0, stdout="", stderr="")

    monkeypatch.setattr(pto_isa, "_run_git", fake_run_git)
    monkeypatch.setattr(pto_isa, "_land_on_commit", lambda *args, **kwargs: next(land_results))

    assert pto_isa._clone(target, PIN_A, verbose=False)
    assert clone_remotes == [
        "https://github.com/hw-native-sys/pto-isa.git",
        "https://github.com/hw-native-sys/pto-isa.git",
        "https://github.com/hw-native-sys/pto-isa.git",
        "https://gitcode.com/luohuan40/pto-isa.git",
    ]
    assert sleeps == [2, 4]


def test_clone_falls_back_to_gitcode_after_three_github_clone_failures(tmp_path, monkeypatch):
    target = tmp_path / "build" / "pto-isa"
    clone_remotes = []

    monkeypatch.setattr(pto_isa, "_is_git_available", lambda: True)
    monkeypatch.setattr(pto_isa.time, "sleep", lambda _seconds: None)

    def fake_run_git(args, cwd=None, timeout=30, check=False):
        assert args[:2] == ["clone", "--no-checkout"]
        remote = args[2]
        clone_remotes.append(remote)
        returncode = 1 if remote == "https://github.com/hw-native-sys/pto-isa.git" else 0
        return subprocess.CompletedProcess(["git", *args], returncode=returncode, stdout="", stderr="unavailable")

    monkeypatch.setattr(pto_isa, "_run_git", fake_run_git)
    monkeypatch.setattr(pto_isa, "_land_on_commit", lambda *args, **kwargs: True)

    assert pto_isa._clone(target, PIN_A, verbose=False)
    assert clone_remotes == [
        "https://github.com/hw-native-sys/pto-isa.git",
        "https://github.com/hw-native-sys/pto-isa.git",
        "https://github.com/hw-native-sys/pto-isa.git",
        "https://gitcode.com/luohuan40/pto-isa.git",
    ]


def test_ensure_pto_isa_root_reuses_pristine_checkout(tmp_path, monkeypatch):
    clone_path = tmp_path / "build" / "pto-isa"
    (clone_path / "include").mkdir(parents=True)
    checked = []

    monkeypatch.setattr(pto_isa, "read_pto_isa_pin", lambda: PIN_A)
    monkeypatch.setattr(pto_isa, "get_pto_isa_clone_path", lambda: clone_path)
    monkeypatch.setattr(pto_isa, "_clone", lambda *a, **k: pytest.fail("unexpected clone of pristine checkout"))
    monkeypatch.setattr(
        pto_isa,
        "_is_pristine_at_commit",
        lambda path, commit, verbose=False: checked.append((path, commit)) or True,
    )
    monkeypatch.setattr(pto_isa, "get_pto_isa_head", lambda root: PIN_A)

    assert pto_isa.ensure_pto_isa_root(verbose=True) == str(clone_path.resolve())
    assert checked == [(clone_path, PIN_A)]  # reused as-is, no checkout, no clone


@pytest.mark.parametrize("existing", [False, True], ids=["missing", "dirty"])
def test_ensure_pto_isa_root_clones_and_checks_fresh_checkout(tmp_path, monkeypatch, existing):
    clone_path = tmp_path / "build" / "pto-isa"
    if existing:
        (clone_path / "include").mkdir(parents=True)
    monkeypatch.setattr(pto_isa, "read_pto_isa_pin", lambda: PIN_A)
    monkeypatch.setattr(pto_isa, "get_pto_isa_clone_path", lambda: clone_path)
    events = []

    def check_checkout(path, commit, verbose=False):
        assert (path / "include").is_dir()
        events.append(("check", path, commit))
        return ("clone", path, commit) in events

    def fake_clone(path, commit, verbose=False):
        events.append(("clone", path, commit))
        (path / "include").mkdir(parents=True, exist_ok=True)
        return True

    monkeypatch.setattr(pto_isa, "_is_pristine_at_commit", check_checkout)
    monkeypatch.setattr(pto_isa, "_clone", fake_clone)
    assert pto_isa.ensure_pto_isa_root() == str(clone_path.resolve())
    initial = [("check", clone_path, PIN_A)] if existing else []
    assert events == initial + [("clone", clone_path, PIN_A), ("check", clone_path, PIN_A)]


def test_ensure_pto_isa_root_rejects_when_reclone_lands_wrong_commit(tmp_path, monkeypatch):
    clone_path = tmp_path / "build" / "pto-isa"
    (clone_path / "include").mkdir(parents=True)

    monkeypatch.setattr(pto_isa, "read_pto_isa_pin", lambda: PIN_A)
    monkeypatch.setattr(pto_isa, "get_pto_isa_clone_path", lambda: clone_path)
    monkeypatch.setattr(pto_isa, "_is_pristine_at_commit", lambda path, commit, verbose=False: False)
    monkeypatch.setattr(pto_isa, "get_pto_isa_head", lambda root: PIN_B)
    monkeypatch.setattr(pto_isa, "_clone", lambda path, commit, verbose=False: True)

    with pytest.raises(OSError, match="PTO-ISA not available"):
        pto_isa.ensure_pto_isa_root()


def test_is_pristine_at_commit_true_when_clean_and_at_pin(tmp_path, monkeypatch):
    monkeypatch.setattr(pto_isa, "get_pto_isa_head", lambda root: PIN_A)

    def fake_run_git(args, cwd=None, timeout=30, check=False):
        assert args == ["--no-optional-locks", "status", "--porcelain"]
        return subprocess.CompletedProcess(["git", *args], returncode=0, stdout="", stderr="")

    monkeypatch.setattr(pto_isa, "_run_git", fake_run_git)
    assert pto_isa._is_pristine_at_commit(tmp_path, PIN_A, verbose=False)


def test_is_pristine_at_commit_false_when_dirty(tmp_path, monkeypatch):
    monkeypatch.setattr(pto_isa, "get_pto_isa_head", lambda root: PIN_A)

    def fake_run_git(args, cwd=None, timeout=30, check=False):
        return subprocess.CompletedProcess(
            ["git", *args], returncode=0, stdout=" M docs/isa/TADDDEQRELU.md\n", stderr=""
        )

    monkeypatch.setattr(pto_isa, "_run_git", fake_run_git)
    assert not pto_isa._is_pristine_at_commit(tmp_path, PIN_A, verbose=False)


def test_is_pristine_at_commit_false_when_wrong_head(tmp_path, monkeypatch):
    monkeypatch.setattr(pto_isa, "get_pto_isa_head", lambda root: PIN_B)
    monkeypatch.setattr(pto_isa, "_run_git", lambda *a, **k: pytest.fail("status must not run for a wrong HEAD"))

    assert not pto_isa._is_pristine_at_commit(tmp_path, PIN_A, verbose=False)


def test_land_on_commit_fetches_when_commit_is_missing(tmp_path, monkeypatch):
    calls = []

    def fake_run_git(args, cwd=None, timeout=30, check=False):
        calls.append((args, cwd, check))
        if args == ["checkout", "--detach", "--force", PIN_A] and len([c for c in calls if c[0] == args]) == 1:
            return subprocess.CompletedProcess(["git", *args], returncode=1, stdout="", stderr="missing")
        return subprocess.CompletedProcess(["git", *args], returncode=0, stdout="", stderr="")

    monkeypatch.setattr(pto_isa, "_run_git", fake_run_git)
    monkeypatch.setattr(pto_isa, "get_pto_isa_head", lambda root: PIN_A)

    assert pto_isa._land_on_commit(tmp_path, PIN_A, verbose=False)
    assert calls == [
        (["checkout", "--detach", "--force", PIN_A], tmp_path, False),
        (["fetch", "--no-tags", "origin", PIN_A], tmp_path, False),
        (["checkout", "--detach", "--force", PIN_A], tmp_path, False),
    ]


def test_land_on_commit_falls_back_when_exact_fetch_is_unsupported(tmp_path, monkeypatch):
    calls = []

    def fake_run_git(args, cwd=None, timeout=30, check=False):
        calls.append((args, cwd, check))
        if args == ["checkout", "--detach", "--force", PIN_A] and len([c for c in calls if c[0] == args]) == 1:
            return subprocess.CompletedProcess(["git", *args], returncode=1, stdout="", stderr="missing")
        if args == ["fetch", "--no-tags", "origin", PIN_A]:
            return subprocess.CompletedProcess(["git", *args], returncode=1, stdout="", stderr="not our ref")
        return subprocess.CompletedProcess(["git", *args], returncode=0, stdout="", stderr="")

    monkeypatch.setattr(pto_isa, "_run_git", fake_run_git)
    monkeypatch.setattr(pto_isa, "get_pto_isa_head", lambda root: PIN_A)

    assert pto_isa._land_on_commit(tmp_path, PIN_A, verbose=False)
    assert calls == [
        (["checkout", "--detach", "--force", PIN_A], tmp_path, False),
        (["fetch", "--no-tags", "origin", PIN_A], tmp_path, False),
        (["fetch", "origin"], tmp_path, False),
        (["checkout", "--detach", "--force", PIN_A], tmp_path, False),
    ]


def test_land_on_commit_retries_dubious_ownership_with_safe_directory(tmp_path, monkeypatch):
    calls = []
    dubious = "fatal: detected dubious ownership in repository\nsafe.directory"
    safe_arg = f"safe.directory={tmp_path.resolve()}"

    def fake_run_git(args, cwd=None, timeout=30, check=False):
        calls.append((args, cwd, check))
        if args == ["checkout", "--detach", "--force", PIN_A]:
            return subprocess.CompletedProcess(["git", *args], returncode=128, stdout="", stderr=dubious)
        return subprocess.CompletedProcess(["git", *args], returncode=0, stdout="", stderr="")

    monkeypatch.setattr(pto_isa, "_run_git", fake_run_git)
    monkeypatch.setattr(pto_isa, "get_pto_isa_head", lambda root: PIN_A)

    assert pto_isa._land_on_commit(tmp_path, PIN_A, verbose=False)
    assert calls == [
        (["checkout", "--detach", "--force", PIN_A], tmp_path, False),
        (["-c", safe_arg, "checkout", "--detach", "--force", PIN_A], tmp_path, False),
    ]


def test_write_pto_isa_build_metadata_records_pin_and_actual_head(tmp_path, monkeypatch):
    monkeypatch.setattr(pto_isa, "read_pto_isa_pin", lambda: PIN_A)
    monkeypatch.setattr(pto_isa, "get_pto_isa_head", lambda root: PIN_A)

    pto_isa.write_pto_isa_build_metadata(tmp_path, str(tmp_path / "pto-isa"), [RUNTIME_A])

    metadata = json.loads((tmp_path / pto_isa.PTO_ISA_BUILD_METADATA).read_text())
    assert metadata["schema_version"] == 3
    assert metadata["required_commit_from_pin"] == PIN_A
    assert metadata["actual_checkout_commit"] == PIN_A
    assert metadata["checkout_path"] == str((tmp_path / "pto-isa").resolve())
    assert metadata["runtime_artifacts"][RUNTIME_A]["required_commit_from_pin"] == PIN_A
    assert metadata["runtime_artifacts"][RUNTIME_A]["actual_checkout_commit"] == PIN_A


def test_write_pto_isa_build_metadata_preserves_other_runtime_entries(tmp_path, monkeypatch):
    (tmp_path / pto_isa.PTO_ISA_BUILD_METADATA).write_text(
        json.dumps(
            {
                "schema_version": 3,
                "runtime_artifacts": {
                    RUNTIME_A: {
                        "required_commit_from_pin": PIN_B,
                        "actual_checkout_commit": PIN_B,
                    }
                },
            }
        )
        + "\n"
    )
    monkeypatch.setattr(pto_isa, "read_pto_isa_pin", lambda: PIN_A)
    monkeypatch.setattr(pto_isa, "get_pto_isa_head", lambda root: PIN_A)

    pto_isa.write_pto_isa_build_metadata(tmp_path, str(tmp_path / "pto-isa"), [RUNTIME_B])

    metadata = json.loads((tmp_path / pto_isa.PTO_ISA_BUILD_METADATA).read_text())
    assert metadata["runtime_artifacts"][RUNTIME_A]["required_commit_from_pin"] == PIN_B
    assert metadata["runtime_artifacts"][RUNTIME_B]["required_commit_from_pin"] == PIN_A


def test_write_pto_isa_build_metadata_rejects_mismatch(tmp_path, monkeypatch):
    monkeypatch.setattr(pto_isa, "read_pto_isa_pin", lambda: PIN_A)
    monkeypatch.setattr(pto_isa, "get_pto_isa_head", lambda root: PIN_B)

    with pytest.raises(RuntimeError, match="PTO-ISA checkout mismatch"):
        pto_isa.write_pto_isa_build_metadata(tmp_path, str(tmp_path / "pto-isa"), [RUNTIME_A])


def test_validate_runtime_pto_isa_current_pin_accepts_matching_metadata(tmp_path, monkeypatch):
    (tmp_path / pto_isa.PTO_ISA_BUILD_METADATA).write_text(
        json.dumps(
            {
                "schema_version": 3,
                "runtime_artifacts": {
                    RUNTIME_A: {
                        "required_commit_from_pin": PIN_A,
                        "actual_checkout_commit": PIN_A,
                    },
                    RUNTIME_B: {
                        "required_commit_from_pin": PIN_B,
                        "actual_checkout_commit": PIN_B,
                    },
                },
            }
        )
        + "\n"
    )
    monkeypatch.setattr(pto_isa, "read_pto_isa_pin", lambda: PIN_A)

    pto_isa.validate_runtime_pto_isa_current_pin(tmp_path, runtime_key=RUNTIME_A)


def test_validate_runtime_pto_isa_current_pin_rejects_stale_metadata(tmp_path, monkeypatch):
    (tmp_path / pto_isa.PTO_ISA_BUILD_METADATA).write_text(
        json.dumps(
            {
                "schema_version": 3,
                "runtime_artifacts": {
                    RUNTIME_A: {
                        "required_commit_from_pin": PIN_B,
                        "actual_checkout_commit": PIN_B,
                    }
                },
            }
        )
        + "\n"
    )
    monkeypatch.setattr(pto_isa, "read_pto_isa_pin", lambda: PIN_A)

    with pytest.raises(RuntimeError, match="Stale PTO-ISA runtime binaries"):
        pto_isa.validate_runtime_pto_isa_current_pin(tmp_path, runtime_key=RUNTIME_A)


def test_validate_runtime_pto_isa_current_pin_rejects_missing_runtime_entry(tmp_path, monkeypatch):
    (tmp_path / pto_isa.PTO_ISA_BUILD_METADATA).write_text(
        json.dumps(
            {
                "schema_version": 3,
                "runtime_artifacts": {
                    RUNTIME_A: {
                        "required_commit_from_pin": PIN_A,
                        "actual_checkout_commit": PIN_A,
                    }
                },
            }
        )
        + "\n"
    )
    monkeypatch.setattr(pto_isa, "read_pto_isa_pin", lambda: PIN_A)

    with pytest.raises(RuntimeError, match="has no entry for runtime"):
        pto_isa.validate_runtime_pto_isa_current_pin(tmp_path, runtime_key=RUNTIME_B)


def test_validate_runtime_pto_isa_current_pin_accepts_legacy_global_metadata(tmp_path, monkeypatch):
    (tmp_path / pto_isa.PTO_ISA_BUILD_METADATA).write_text(
        json.dumps({"schema_version": 2, "required_commit_from_pin": PIN_A, "actual_checkout_commit": PIN_A}) + "\n"
    )
    monkeypatch.setattr(pto_isa, "read_pto_isa_pin", lambda: PIN_A)

    pto_isa.validate_runtime_pto_isa_current_pin(tmp_path, runtime_key=RUNTIME_A)


def test_validate_runtime_pto_isa_current_pin_rejects_missing_metadata(tmp_path, monkeypatch):
    monkeypatch.setattr(pto_isa, "read_pto_isa_pin", lambda: PIN_A)

    with pytest.raises(RuntimeError, match="Missing PTO-ISA build metadata"):
        pto_isa.validate_runtime_pto_isa_current_pin(tmp_path, runtime_key=RUNTIME_A)
