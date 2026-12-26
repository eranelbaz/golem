#!/usr/bin/env bash
# Recompute the vendored-tree pins exactly as CI's vendor-pin-check does, over
# the git-tracked set (a CI checkout has no untracked files), and rewrite
# vendor/VENDOR_SHA + engine/llama-cpp.lock (llama.cpp) and
# engine/exllamav3.lock (exllamav3). New vendor files must be `git add`ed
# first. usage: scripts/vendor-rehash.sh [--check]
set -euo pipefail
cd "$(dirname "$0")/.."

# Sets `sum` and `n` for one vendored tree.
hash_tree() {
  local untracked files
  untracked="$(git ls-files -o --exclude-standard "$1")"
  [[ -z "$untracked" ]] || { echo "untracked vendor files (git add or remove them first):" >&2; echo "$untracked" >&2; exit 1; }
  files="$(git ls-files -c "$1" | sed "s#^$1/#./#")"
  sum="$(cd "$1" && printf '%s\n' "$files" | LC_ALL=C sort | tr '\n' '\0' |
    xargs -0 -r sha256sum | sha256sum | awk '{print $1}')"
  n="$(printf '%s\n' "$files" | wc -l)"
}
pinned() { sed -n 's/^content_sha256 = \([0-9a-f]*\).*/\1/p' "$1"; }

for tree in llama.cpp exllamav3; do
  case "$tree" in
    llama.cpp) lock=engine/llama-cpp.lock count=vendor/VENDOR_SHA ;;
    exllamav3) lock=engine/exllamav3.lock count=engine/exllamav3.lock ;;
  esac
  hash_tree "vendor/$tree"

  if [[ "${1:-}" == --check ]]; then
    [[ "$sum" == "$(pinned "$count")" && "$sum" == "$(pinned "$lock")" ]] ||
      { echo "PIN DRIFT in vendor/$tree: tree $sum, $count $(pinned "$count"), $lock $(pinned "$lock")"; exit 1; }
    grep -qx "file_count=$n" "$count" || { echo "FILE COUNT DRIFT in vendor/$tree: $n files, $count disagrees"; exit 1; }
    echo "pin ok: vendor/$tree $sum ($n files)"
    continue
  fi

  sed -i "s/^content_sha256 = [0-9a-f]*/content_sha256 = $sum/; s/^file_count=.*/file_count=$n/" "$count" "$lock"
  echo "rehashed: vendor/$tree $sum ($n files)"
done
