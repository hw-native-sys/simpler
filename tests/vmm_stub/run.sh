#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${VMM_STAGE:-$(cd "$HERE/../.." && pwd)}"
PYTHON="${VMM_VENV:-$ROOT/.venv}/bin/python"
if [[ ! -x "$PYTHON" ]]; then PYTHON=python3; fi
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$HERE/.build"
STATUS=0
"$PYTHON" "$HERE/driver.py" > "$HERE/.build/runner.stdout" 2> "$HERE/.build/runner.stderr" || STATUS=$?
printf '%s\n' "$STATUS" > "$HERE/.build/runner.status"
cat "$HERE/.build/runner.stdout"
cat "$HERE/.build/runner.stderr" >&2
if [[ "$STATUS" -ne 0 ]]; then exit "$STATUS"; fi
"$PYTHON" - "$HERE" <<'PY'
import sys
from pathlib import Path

sys.dont_write_bytecode = True
harness = Path(sys.argv[1])
sys.path.insert(0, str(harness))
from protocol import validate_report

validate_report((harness / ".build/runner.stdout").read_text(), 0)
PY
