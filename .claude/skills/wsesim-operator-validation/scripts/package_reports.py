#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Package a closed, report-only delivery and verify its extracted contents."""

import argparse
import hashlib
import json
import os
import re
import tempfile
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit
from zipfile import ZIP_DEFLATED, ZipFile

ENTRIES = {
    "README.md",
    "deployment.html",
    "memory_replay.html",
    "kernel.perfetto.json",
    "execution.perfetto.json",
    "run.html",
    "assets",
}
ROOTS = {"deployment.html", "memory_replay.html", "kernel.perfetto.json", "execution.perfetto.json", "run.html"}
ASSET_SUFFIXES = {
    ".html",
    ".json",
    ".js",
    ".css",
    ".svg",
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".gif",
    ".ico",
    ".woff",
    ".woff2",
    ".ttf",
}
FORBIDDEN_DIRS = {"src", "build", "fixtures", "probe", "logs", "capture", ".git", ".venv", "__pycache__"}


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def literal_dependencies(text):
    patterns = [
        r"url\(\s*[\"\']?([^\s\)\"\']+)",
        r"(?:fetch|import)\(\s*[\"\']([^\"\']+)[\"\']",
        r"\bimport\s+[\"\']([^\"\']+)[\"\']",
        r"\bfrom\s+[\"\'](\.[^\"\']+)[\"\']",
    ]
    return [value for pattern in patterns for value in re.findall(pattern, text)]


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []
        self.mode = None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag in {"style", "script"}:
            self.mode = None if tag == "script" and attrs.get("type", "").endswith("json") else tag
        for key in ("href", "src", "poster", "data"):
            if key in attrs and (key != "data" or tag == "object"):
                self.links.append((attrs[key], tag != "a"))
        if tag == "option" and attrs.get("value", "").endswith(".html"):
            self.links.append((attrs["value"], True))
        if "style" in attrs:
            self.links.extend((value, True) for value in literal_dependencies(attrs["style"]))
        if "srcset" in attrs:
            self.links.extend((value.strip().split()[0], True) for value in attrs["srcset"].split(",") if value.strip())

    def handle_endtag(self, tag):
        if tag == self.mode:
            self.mode = None

    def handle_data(self, text):
        if self.mode:
            self.links.extend((value, True) for value in literal_dependencies(text))


def check_operator(root):  # noqa: PLR0912 - verify one complete report contract
    if {p.name for p in root.iterdir()} != ENTRIES:
        raise ValueError(
            "Report root must contain only README.md, three HTML reports, kernel/execution Perfetto JSON and assets/."
        )
    if not (root / "assets").is_dir() or any(not (root / name).is_file() for name in ENTRIES - {"assets"}):
        raise ValueError("Missing report file or assets directory.")
    files = set()
    for path in root.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"Symlinks are not delivery files: {path}")
        if path.is_dir() and path.name in FORBIDDEN_DIRS:
            raise ValueError(f"Working directory is forbidden in delivery: {path}")
        if path.is_file():
            if path.is_relative_to(root / "assets") and path.suffix.lower() not in ASSET_SUFFIXES:
                raise ValueError(f"Forbidden asset type: {path}")
            files.add(path)
    edges = {}
    for path in files:
        links = []
        if path.suffix.lower() == ".html":
            parser = Links()
            parser.feed(path.read_text(encoding="utf-8"))
            links = parser.links
        elif path.suffix.lower() in {".css", ".js"}:
            links = [(value, True) for value in literal_dependencies(path.read_text(encoding="utf-8"))]
        elif path == root / "README.md":
            links = [(value, False) for value in re.findall(r"\]\(([^)]+)\)", path.read_text(encoding="utf-8"))]
        targets = []
        for value, required in links:
            url = urlsplit(value)
            if url.scheme or url.netloc:
                if url.scheme in {"data", "blob"}:
                    continue
                if url.scheme in {"http", "https", "mailto"} and not required:
                    continue
                raise ValueError(f"External runtime dependency: {path}: {value}")
            target = (path.parent / unquote(url.path)).resolve() if url.path else path
            if not target.is_relative_to(root) or target not in files:
                raise ValueError(f"Missing or out-of-package dependency: {path}: {value}")
            targets.append(target)
        edges[path] = targets
    visited = set()
    pending = [root / name for name in ROOTS | {"README.md"}]
    while pending:
        path = pending.pop()
        if path in visited:
            continue
        visited.add(path)
        pending.extend(edges.get(path, []))
    unused = [
        str(path.relative_to(root)) for path in files if path.is_relative_to(root / "assets") and path not in visited
    ]
    if unused:
        raise ValueError(f"Unreferenced assets: {unused[:5]}")
    return sorted(files)


def check_tree(root):
    """One batch index, separate self-contained report directories per operator."""
    if root.is_symlink() or not (root / "README.md").is_file() or (root / "README.md").is_symlink():
        raise ValueError("The timestamp root must contain a regular Chinese index README.md.")
    children = sorted(p for p in root.iterdir() if p.name != "README.md")
    if not children or any(
        p.is_symlink()
        or not p.is_dir()
        or p.name in FORBIDDEN_DIRS | {"assets"}
        or not re.fullmatch(r"[A-Za-z0-9_-]+", p.name)
        for p in children
    ):
        raise ValueError(
            "Timestamp root must contain only README.md and operator-named directories; no combined reports."
        )
    files = [root / "README.md"]
    for operator in children:
        files.extend(check_operator(operator))
    indexed = set()
    for value in re.findall(r"\]\(([^)]+)\)", (root / "README.md").read_text(encoding="utf-8")):
        url = urlsplit(value)
        if url.scheme or url.netloc:
            raise ValueError("Use local operator links in the run index.")
        target = (root / unquote(url.path)).resolve()
        if target not in files or not target.is_relative_to(root):
            raise ValueError(f"Missing run-index target: {value}")
        if target != root / "README.md":
            indexed.add(target.relative_to(root).parts[0])
    if indexed != {p.name for p in children}:
        raise ValueError("Run README must link every operator delivery.")
    return sorted(files)


def snapshot(files):
    return {p: (p.stat().st_ino, p.stat().st_size, p.stat().st_mtime_ns) for p in files}


def package(directory, archive=None):
    if directory.is_symlink():
        raise ValueError("The report directory must not be a symlink.")
    root = directory.resolve(strict=True)
    if not root.is_dir():
        raise ValueError("Expected a report directory.")
    output = (archive or root.with_name(root.name + ".zip")).absolute()
    if output.suffix.lower() != ".zip" or output.resolve().is_relative_to(root):
        raise ValueError("Write a .zip outside the report directory.")
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.is_symlink() or output.with_name(output.name + ".sha256").is_symlink():
        raise ValueError("Do not replace a symlink with an archive/checksum.")
    files = check_tree(root)
    before = snapshot(files)
    hashes = {}
    temporary = None
    checksum_temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix="." + output.name + ".", suffix=".tmp", dir=output.parent, delete=False
        ) as stream:
            temporary = Path(stream.name)
        with ZipFile(temporary, "w", compression=ZIP_DEFLATED, compresslevel=6) as bundle:
            for path in files:
                name = root.name + "/" + path.relative_to(root).as_posix()
                hasher = hashlib.sha256()
                with path.open("rb") as source, bundle.open(name, "w", force_zip64=True) as target:
                    for block in iter(lambda: source.read(1024 * 1024), b""):
                        target.write(block)
                        hasher.update(block)
                hashes[path.relative_to(root).as_posix()] = hasher.hexdigest()
        if check_tree(root) != files or snapshot(files) != before:
            raise ValueError("Report directory changed while packaging; freeze it and retry.")
        with ZipFile(temporary) as bundle, tempfile.TemporaryDirectory(prefix="wsesim-report-extract-") as extracted:
            expected = {root.name + "/" + name for name in hashes}
            if set(bundle.namelist()) != expected or len(bundle.namelist()) != len(expected):
                raise ValueError("Archive file list is inconsistent.")
            # Names are constructed only from validated descendants; extract no external names.
            bundle.extractall(extracted)
            extracted_root = Path(extracted).resolve() / root.name
            recovered = check_tree(extracted_root)
            if {p.relative_to(extracted_root).as_posix() for p in recovered} != set(hashes):
                raise ValueError("Extracted file list differs from delivery.")
            for path in recovered:
                if digest(path) != hashes[path.relative_to(extracted_root).as_posix()]:
                    raise ValueError(f"Extracted file hash differs: {path}")
        if check_tree(root) != files or snapshot(files) != before:
            raise ValueError("Report directory changed during archive verification; freeze it and retry.")
        checksum = digest(temporary)
        checksum_path = output.with_name(output.name + ".sha256")
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            prefix="." + checksum_path.name + ".",
            suffix=".tmp",
            dir=output.parent,
            delete=False,
        ) as stream:
            checksum_temporary = Path(stream.name)
            stream.write(checksum + "  " + output.name + "\n")
        os.replace(temporary, output)
        temporary = None
        os.replace(checksum_temporary, checksum_path)
        checksum_temporary = None
        return {
            "status": "PASS",
            "archive": str(output),
            "checksum_file": str(checksum_path),
            "sha256": checksum,
            "archive_bytes": output.stat().st_size,
            "source_bytes": sum(p.stat().st_size for p in files),
            "files": len(files),
            "extracted_hashes_match": True,
            "extracted_links_closed": True,
            "scope": "archive structure/content/dependency checks; numerical and player-control acceptance is separate",
        }
    finally:
        for path in (temporary, checksum_temporary):
            if path is not None:
                path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="finalized report-only timestamp directory")
    parser.add_argument(
        "--archive", type=Path, help="destination ZIP outside that directory; default is its sibling .zip"
    )
    args = parser.parse_args()
    try:
        print(json.dumps(package(args.directory, args.archive), ensure_ascii=False, indent=2))
    except (ValueError, OSError) as error:
        parser.exit(1, str(error) + "\n")


if __name__ == "__main__":
    main()
