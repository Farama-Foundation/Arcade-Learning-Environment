#!/bin/bash
# Writes `native=true|false` to $GITHUB_OUTPUT. Unrecognised paths count as native,
# so a new file triggers the full PR checks unless it is explicitly listed here.
set -euo pipefail

native=true
if [[ "${EVENT:-}" == "pull_request" ]]; then
    # The first parent of the PR merge commit is the base branch.
    # --no-renames lists both sides of a move, e.g. src/foo.cpp -> docs/foo.cpp.
    files="$(git -c core.quotePath=false diff --name-only --no-renames HEAD^1 HEAD)"
    if [[ -n "$files" ]]; then
        native=false
    fi
    while IFS= read -r file; do
        case "$file" in
            "") ;;
            .github/workflows/build-python.yml | \
            .github/workflows/build-wasm.yml | \
            .github/workflows/sanitizers.yml | \
            .github/actions/* | .github/docker/*)
                native=true
                echo "Native change: $file"
                ;;
            docs/* | .github/* | README.md | CHANGELOG.md | CONTRIBUTING.md) ;;
            *)
                native=true
                echo "Native change: $file"
                ;;
        esac
    done <<< "$files"
fi

echo "native=$native" | tee -a "$GITHUB_OUTPUT"
