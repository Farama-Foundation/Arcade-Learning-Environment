#!/bin/bash
# Usage: PYTHON_VERSION=3.11 [REQUIREMENTS=...] [PYTEST_ARGS=...] test.sh
set -euo pipefail

tag="cp${PYTHON_VERSION//./}"
shopt -s nullglob
wheels=(wheelhouse/ale_py-*-"$tag"-"$tag"-*.whl)
if [[ ${#wheels[@]} -ne 1 ]]; then
    echo "Expected one $tag wheel in wheelhouse/, found ${#wheels[@]}: ${wheels[*]-}"
    exit 1
fi

# A new environment each time, so earlier installs cannot affect this one.
venv="$(mktemp -d)/venv"
python -m venv "$venv"
if [[ -d "$venv/Scripts" ]]; then
    python="$venv/Scripts/python.exe"
else
    python="$venv/bin/python"
fi

# REQUIREMENTS and PYTEST_ARGS are intentionally split on whitespace.
# shellcheck disable=SC2086
"$python" -m pip install "./${wheels[0]}[test]" ${REQUIREMENTS:-}
# shellcheck disable=SC2086
"$python" -m pytest ${PYTEST_ARGS:-}
