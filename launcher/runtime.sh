#!/usr/bin/env bash
# stdout is the selected Python executable; installation progress goes to stderr.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
matches() {
    "$1" -c 'import sys; from importlib.metadata import version; sys.exit(not (sys.version_info[:2] == (3, 11) and all(version(k) == v for k,v in (("torch","2.12.1+cu126"),("megatron-core","0.16.1"),("numpy","1.26.4"),("einops","0.8.1")))))' >/dev/null 2>&1
}
if [[ -n "${DF_PYTHON:-}" ]]; then
    python_bin="$(command -v -- "$DF_PYTHON")" || { echo "Cannot find the interpreter specified by DF_PYTHON=$DF_PYTHON" >&2; exit 2; }
    python_bin="$(cd -- "$(dirname -- "$python_bin")" && pwd -P)/$(basename -- "$python_bin")"
    matches "$python_bin" || { echo 'DF_PYTHON must point to a Python 3.11 environment with the pinned package versions in requirements.txt.' >&2; exit 2; }
    printf '%s\n' "$python_bin"
    exit 0
fi
for candidate in "$root/.venv/bin/python" "$(command -v python3 || true)" "$(command -v python3.11 || true)"; do
    if [[ -x "$candidate" ]] && matches "$candidate"; then
        printf '%s\n' "$candidate"
        exit 0
    fi
done
if [[ -L "$root/.venv" ]]; then
    echo 'The local .venv symlink points to an incompatible environment. Set DF_PYTHON to a matching interpreter.' >&2
    exit 2
fi
builder="${PYTHON311:-python3.11}"
if ! "$builder" -c 'import sys; sys.exit(sys.version_info[:2] != (3,11))'; then
    echo 'Python 3.11 is required. Set PYTHON311 to a Python 3.11 interpreter or DF_PYTHON to an environment with the pinned dependencies.' >&2
    exit 2
fi
(
    flock -x 9
    if ! [[ -x "$root/.venv/bin/python" ]] || ! matches "$root/.venv/bin/python"; then
        "$builder" -m venv "$root/.venv"
        "$root/.venv/bin/python" -m pip install --disable-pip-version-check -r "$root/requirements.txt"
    fi
) 9>"$root/.bootstrap.lock" >&2
printf '%s\n' "$root/.venv/bin/python"
