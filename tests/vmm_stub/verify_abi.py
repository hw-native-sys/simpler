from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

SYMBOLS = {
    "aclInit",
    "aclrtSetDevice",
    "aclrtGetDevice",
    "aclrtGetCurrentContext",
    "aclrtSetCurrentContext",
    "aclrtMemcpy",
    "aclrtMemGetAllocationGranularity",
    "aclrtMallocPhysical",
    "aclrtFreePhysical",
    "aclrtReserveMemAddress",
    "aclrtReleaseMemAddress",
    "aclrtMapMem",
    "aclrtUnmapMem",
    "aclrtMemSetAccess",
    "aclrtMemExportToShareableHandle",
    "aclrtMemImportFromShareableHandle",
}


def main() -> None:
    root = Path(sys.argv[1])
    source = (root / "python/bindings/task_interface.cpp").read_text(encoding="utf-8")
    body = source.split("class AclRuntimeApi {", 1)[1].split("AclRuntimeApi &acl_api()", 1)[0]
    resolved = set(re.findall(r'resolve_symbol\("(acl\w+)"\)', body))
    if resolved != SYMBOLS:
        raise RuntimeError(f"Pinned ACL manifest drift: missing={resolved - SYMBOLS}, stale={SYMBOLS - resolved}")
    if len(sys.argv) > 2:
        result = subprocess.run(["nm", "-D", "--defined-only", sys.argv[2]], check=True, capture_output=True, text=True)
        exports = {line.split()[-1] for line in result.stdout.splitlines() if line.split()}
        acl_exports = {name for name in exports if name.startswith("acl")}
        if acl_exports != SYMBOLS:
            raise RuntimeError(f"ACL export mismatch: missing={SYMBOLS - acl_exports}, extra={acl_exports - SYMBOLS}")


if __name__ == "__main__":
    main()
