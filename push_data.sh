#!/usr/bin/env bash
# Copy data/pool_snapshots.csv into a separate PRIVATE git repo and push it (run daily by a systemd timer).
# Never pushes data into this public code repo. The data repo is a clone whose remote uses an SSH alias with a
# deploy key limited to that repo (see systemd/orca-push-data.service.example).
#
# Env: ORCA_DATA_REPO  path of the data repo clone (default ~/orca_bot_data)
#      ORCA_DATA_REMOTE substring the clone's origin URL must contain (default orca_bot_data)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="$ROOT/data/pool_snapshots.csv"
REPO="${ORCA_DATA_REPO:-$HOME/orca_bot_data}"
EXPECT_REMOTE="${ORCA_DATA_REMOTE:-orca_bot_data}"
DST_NAME="pool_snapshots.csv"
BRANCH="main"

log() { echo "[$(date -u '+%Y-%m-%d %H:%M:%S')] $*"; }
die() { log "ERROR: $*" >&2; exit 1; }

[ -f "$SRC" ] || die "source not found: $SRC"
[ -d "$REPO/.git" ] || die "data repo clone not found: $REPO"
cd "$REPO"

# safety: only ever push into the private data repo, never into the public code repo
url="$(git remote get-url origin)"
[[ "$url" == *"$EXPECT_REMOTE"* ]] || die "origin '$url' does not look like the data repo ($EXPECT_REMOTE)"
[ "$(cd "$REPO" && pwd -P)" != "$(cd "$ROOT" && pwd -P)" ] || die "data repo must not be the code repo"

# bring in remote changes (e.g. a README edited on GitHub); skipped while the remote is still empty
if git ls-remote --exit-code --heads origin "$BRANCH" >/dev/null 2>&1; then
    git pull --rebase -q origin "$BRANCH"
else
    git symbolic-ref HEAD "refs/heads/$BRANCH"
fi

# safety: the CSV only grows; refuse to replace a longer committed file (truncated/corrupted source)
new_rows=$(wc -l < "$SRC")
old_rows=0
[ -f "$DST_NAME" ] && old_rows=$(wc -l < "$DST_NAME")
[ "$new_rows" -ge "$old_rows" ] || die "source has $new_rows lines, committed file has $old_rows: not overwriting"
head -1 "$SRC" | grep -q '^ts_utc,' || die "unexpected CSV header in $SRC"

# copy via a temp file so a half-written copy never lands in the repo
cp "$SRC" "$DST_NAME.tmp" && mv "$DST_NAME.tmp" "$DST_NAME"
git add "$DST_NAME"
if git diff --cached --quiet; then
    log "no changes ($new_rows lines)"
    exit 0
fi
last_ts=$(tail -1 "$DST_NAME" | cut -d, -f1)
git commit -q -m "snapshots: $((new_rows - 1)) rows, last $last_ts UTC"

# retry the push on network/DNS failures
for delay in 30 120 300 0; do
    if git push -q origin "$BRANCH" 2>&1; then
        log "pushed $((new_rows - 1)) rows (last $last_ts UTC)"
        exit 0
    fi
    [ "$delay" -gt 0 ] || break
    log "push failed, retry in ${delay}s"
    sleep "$delay"
done
die "push failed; the commit stays local and goes out with the next run"
