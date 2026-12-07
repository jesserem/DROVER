#!/bin/bash
# Fetch upstream AFL at the commit our runs used and apply our modifications to it (afl_pcond.patch).
#   bash llm_baselines/afl/setup.sh            # into llm_baselines/afl/upstream
#   AFL_UPSTREAM=<dir> bash .../setup.sh        # elsewhere; then export AFL_UPSTREAM=<dir> for the runs
# Upstream AFL has no licence, so this repository ships only the adapter (pcond/) and the patch, which has no
# context lines (hence --unidiff-zero). The checkout
# leaves out upstream's vrp/ instance folder (about 96,000 files), which the adapter does not use.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
DEST=${AFL_UPSTREAM:-$HERE/upstream}
URL=https://github.com/ZHANG-NI/AFL.git
COMMIT=602c6be26f98204e514adef982577a9d5d5c215f

if [ ! -d "$DEST/.git" ]; then
    git clone --quiet --filter=blob:none --no-checkout "$URL" "$DEST"
    git -C "$DEST" sparse-checkout set --no-cone '/*' '!/vrp/'
fi
git -C "$DEST" checkout --quiet "$COMMIT"
if git -C "$DEST" apply --unidiff-zero --reverse --check "$HERE/afl_pcond.patch" 2>/dev/null; then
    echo "AFL at $DEST is already patched"
else
    git -C "$DEST" apply --unidiff-zero "$HERE/afl_pcond.patch"
    echo "AFL $COMMIT checked out in $DEST and patched (git -C $DEST diff shows the changes)"
fi
