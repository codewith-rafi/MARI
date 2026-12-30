#!/usr/bin/env bash
# Copy the committed state to a shared folder, as a git bundle (for builders) and a zip (to open anywhere).
set -euo pipefail
target="${1:?usage: publish.sh DIRECTORY}"
[ -z "$(git status --porcelain)" ] || { echo "commit first" >&2; exit 1; }
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
git bundle create "$work/mari.bundle" --all
git archive --format=zip --prefix=mari/ -o "$work/mari-source.zip" HEAD
mkdir -p "$target"
cp "$work/mari.bundle" "$work/mari-source.zip" "$target/"
git log -1 --format='%h %s' | tee "$target/VERSION.txt"
