#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${VMM_STAGE:-$(cd "$HERE/../.." && pwd)}"
PYTHON="${VMM_VENV:-$ROOT/.venv}/bin/python"
if [[ ! -x "$PYTHON" ]]; then PYTHON=python3; fi
"$PYTHON" "$HERE/verify_abi.py" "$ROOT"
for SPEC in normal:0 import_map:1 close_unmap:2 private:3 no_dup:4 wrong_close:5 leak:6 release_forget:7 shadow_alias:8 checkpoint_decoy:9 short_partial:10 overwide_partial:11; do
  NAME="${SPEC%:*}"
  MODE="${SPEC#*:}"
  mkdir -p "$HERE/.build/$NAME"
  "${CC:-cc}" -std=c11 -O2 -fPIC -shared -Wall -Wextra -Werror \
    -Wl,-soname,libascendcl.so -Wl,-z,defs -DVMM_MODE="$MODE" \
    "-DVMM_NAME=\"$NAME\"" "$HERE/acl_stub.c" -o "$HERE/.build/$NAME/libascendcl.so"
  "$PYTHON" "$HERE/verify_abi.py" "$ROOT" "$HERE/.build/$NAME/libascendcl.so"
done
"${CC:-cc}" -std=c11 -O2 -fPIC -shared -Wall -Wextra -Werror \
  -Wl,-soname,libvmm_abi_tap.so -Wl,-z,defs "$HERE/abi_tap.c" -ldl -o "$HERE/.build/libvmm_abi_tap.so"
"${CC:-cc}" -std=c11 -O2 -fPIC -shared -Wall -Wextra -Werror \
  -Wl,-soname,libvmm_temporal_gate.so -Wl,-z,defs "$HERE/temporal_gate.c" -ldl -pthread \
  -o "$HERE/.build/libvmm_temporal_gate.so"
"${CC:-cc}" -std=c11 -O2 -fPIC -shared -Wall -Wextra -Werror \
  -Wl,-soname,libvmm_copy_sentry.so -Wl,-z,defs "$HERE/copy_sentry.c" -ldl \
  -o "$HERE/.build/libvmm_copy_sentry.so"
"${CC:-cc}" -std=c11 -O2 -fPIC -shared -Wall -Wextra -Werror \
  -Wl,-soname,libvmm_error_gate.so -Wl,-z,defs "$HERE/error_gate.c" -ldl -pthread \
  -o "$HERE/.build/libvmm_error_gate.so"
for SPEC in short:10 overwide:11; do
  NAME="${SPEC%:*}"
  MODE="${SPEC#*:}"
  REPLAY="$HERE/.build/inherited_$NAME"
  mkdir -p "$REPLAY/.build"
  cp "$HERE/"*.py "$REPLAY/"
  cp "$HERE/inherited/"*.py "$REPLAY/"
  for VARIANT in normal import_map close_unmap private no_dup wrong_close leak release_forget shadow_alias checkpoint_decoy; do
    mkdir -p "$REPLAY/.build/$VARIANT"
    cp "$HERE/.build/$VARIANT/libascendcl.so" "$REPLAY/.build/$VARIANT/"
  done
  cp "$HERE/.build/libvmm_abi_tap.so" "$REPLAY/.build/"
  "${CC:-cc}" -std=c11 -O2 -fPIC -shared -Wall -Wextra -Werror \
    -Wl,-soname,libascendcl.so -Wl,-z,defs -DVMM_MODE="$MODE" \
    '-DVMM_NAME="normal"' "$HERE/acl_stub.c" -o "$REPLAY/.build/normal/libascendcl.so"
  "$PYTHON" "$HERE/verify_abi.py" "$ROOT" "$REPLAY/.build/normal/libascendcl.so"
done
