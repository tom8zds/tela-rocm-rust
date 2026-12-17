#!/usr/bin/env bash
# Export a clean public tree from tela-rocm-rust without touching the source
# checkout, pushing anywhere or contacting the network.
#
# Usage:
#   tools/export-public.sh [--ref REF] [--bare] [--strict-paths] DEST
#
#   DEST            New directory to populate (or new local bare repository
#                   path when --bare is given). It must not exist non-empty.
#                   /tmp and paths inside the source tree are refused (except
#                   .scratch/ for dry runs).
#   --ref REF       Git ref to export (default: HEAD).
#   --bare          Initialize DEST as a local bare git repository containing
#                   one commit of the exported tree.
#   --strict-paths  Treat personal-path warnings as errors (exit 1).
#
# The source tree is read only: all file access goes through `git archive`.
# Exclusions are listed below so the public surface stays reviewable.
set -euo pipefail

usage() {
    sed -n '2,19p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

die() {
    echo "export-public: error: $*" >&2
    exit 1
}

BARE=0
STRICT_PATHS=0
REF="HEAD"
DEST=""

while [ $# -gt 0 ]; do
    case "$1" in
        --bare) BARE=1 ;;
        --ref)
            shift
            [ $# -gt 0 ] || die "--ref requires a value"
            REF="$1"
            ;;
        --strict-paths) STRICT_PATHS=1 ;;
        -h|--help)
            usage
            exit 0
            ;;
        -*)
            echo "export-public: unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
        *)
            [ -z "$DEST" ] || die "only one destination may be given"
            DEST="$1"
            ;;
    esac
    shift
done

[ -n "$DEST" ] || { usage >&2; exit 2; }

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
SRC_ROOT="$(cd "$SCRIPT_DIR/.." && pwd -P)"
DEST_ABS="$(realpath -m -- "$DEST")"

case "$DEST_ABS" in
    /tmp|/tmp/*) die "refusing to write under /tmp (use .scratch/ or another non-/tmp path)" ;;
esac

case "$DEST_ABS" in
    "$SRC_ROOT"|"$SRC_ROOT"/*)
        case "$DEST_ABS" in
            "$SRC_ROOT/.scratch"/*) ;;
            *) die "refusing to write inside the source tree (only .scratch/ is allowed)" ;;
        esac
        ;;
esac

if [ -e "$DEST_ABS" ] && [ -n "$(ls -A "$DEST_ABS" 2>/dev/null || true)" ]; then
    die "destination exists and is not empty: $DEST_ABS"
fi

if ! git -C "$SRC_ROOT" rev-parse --verify "$REF^{tree}" >/dev/null 2>&1; then
    die "invalid git ref: $REF"
fi

# Paths excluded from the public export (tracked-tree paths; untracked files
# such as .ceo/, .scratch/, .claude/ and local docs are never archived).
EXCLUDES=(
    reference
    .ceo
    .scratch
    .claude
    .bash-out.txt
    docs/Video-Optimization-2026-12-15.md
    docs/image_performance_analyze.md
    tools/__pycache__
)

# Patterns removed from the staged tree before publishing. Model weights and
# generated media/credentials must never be exported.
FILTER_EXPR=(
    -name '*.pyc'
    -o -name '*.log'
    -o -name '*.db'
    -o -name '*.db-wal'
    -o -name '*.db-shm'
    -o -name '*.sqlite'
    -o -name '*.sqlite3'
    -o -name '*.sqlite-*'
    -o -name '.env'
    -o -name '.env.*'
    -o -name '*.pem'
    -o -name '*.key'
    -o -name '*.mp4'
    -o -name '*.mov'
    -o -name '*.wav'
    -o -name '*.webm'
    -o -name '*.safetensors'
)

# Hard secret scan: any hit aborts the export.
SECRET_RE='(AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9_]{20,}|github_pat_[A-Za-z0-9_]{20,}|xox[baprs]-[A-Za-z0-9-]{10,}|hf_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}|-----BEGIN ([A-Z ]+ )?PRIVATE KEY-----|eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}|(api[_-]?key|secret|token|passw(or)?d|credential|auth)[[:space:]]*[:=][[:space:]]*["'"'"'][^"'"'"']{8,}["'"'"']|Authorization:[[:space:]]*Bearer[[:space:]]+[A-Za-z0-9._-]{8,})'

# Personal-path / internal-environment warnings.
PERSONAL_RE='(D:\\|D:/Develop|Oray|C:\\Users)'

PARENT="$(dirname "$DEST_ABS")"
mkdir -p "$PARENT"
STAGE="$(mktemp -d "$PARENT/.export-stage.XXXXXX")"
cleanup() {
    if [ -n "${STAGE:-}" ] && [ -d "$STAGE" ]; then
        rm -rf -- "$STAGE"
    fi
}
trap cleanup EXIT

PATHSPECS=('.')
for e in "${EXCLUDES[@]}"; do
    PATHSPECS+=(":(exclude)$e")
done

git -C "$SRC_ROOT" archive --format=tar "$REF" -- "${PATHSPECS[@]}" | tar -xf - -C "$STAGE"

# Remove filtered artifacts from the staged copy, then prune empty dirs.
find "$STAGE" -type f \( "${FILTER_EXPR[@]}" \) -print -delete
find "$STAGE" -depth -type d -empty -delete

# Verify forbidden paths/artifacts are absent.
RESIDUAL="$(find "$STAGE" \( \
    -name '.ceo' -o -name '.scratch' -o -name '.claude' -o -name 'reference' \
    -o -name '__pycache__' -o -name '*.pyc' -o -name '*.safetensors' \
    -o -name '*.mp4' -o -name '*.mov' -o -name '*.wav' -o -name '*.webm' \
    -o -name '*.pem' -o -name '*.key' -o -name '.env' -o -name '.env.*' \
    -o -name '*.db' -o -name '*.sqlite*' -o -name '*.log' \
    \) -print)"
if [ -n "$RESIDUAL" ]; then
    echo "$RESIDUAL" >&2
    die "excluded path or artifact leaked into export"
fi

# Hard secret scan over the staged tree (skip this scanner's own definitions).
SECRET_HITS="$(grep -rInE --exclude=export-public.sh "$SECRET_RE" "$STAGE" 2>/dev/null || true)"
if [ -n "$SECRET_HITS" ]; then
    echo "$SECRET_HITS" >&2
    die "secret-like pattern matched in export"
fi

# Personal-path warnings (some protected files may still contain these).
PERSONAL_HITS="$(grep -rInE --exclude=export-public.sh "$PERSONAL_RE" "$STAGE" 2>/dev/null || true)"
PERSONAL_COUNT=0
if [ -n "$PERSONAL_HITS" ]; then
    PERSONAL_COUNT="$(printf '%s\n' "$PERSONAL_HITS" | wc -l | tr -d ' ')"
    echo "export-public: warning: $PERSONAL_COUNT personal-path line(s) remain:" >&2
    printf '%s\n' "$PERSONAL_HITS" >&2
    if [ "$STRICT_PATHS" -eq 1 ]; then
        die "personal-path warnings present (--strict-paths)"
    fi
fi

FILE_COUNT="$(find "$STAGE" -type f | wc -l | tr -d ' ')"
SIZE_KB="$(du -sk "$STAGE" | cut -f1)"

if [ "$BARE" -eq 1 ]; then
    [ ! -e "$DEST_ABS" ] || die "destination already exists: $DEST_ABS"
    git -C "$STAGE" init -q
    git -C "$STAGE" config user.name "tela-rocm-rust contributors"
    git -C "$STAGE" config user.email "noreply@example.invalid"
    git -C "$STAGE" add -A
    git -C "$STAGE" -c commit.gpgsign=false commit -q -m "Public export of $REF"
    git clone -q --bare "$STAGE" "$DEST_ABS"
    BARE_COUNT="$(git --git-dir="$DEST_ABS" ls-tree -r --name-only HEAD | wc -l | tr -d ' ')"
    BARE_SECRET="$(git --git-dir="$DEST_ABS" grep -I -n -E "$SECRET_RE" HEAD -- . ':(exclude)tools/export-public.sh' 2>/dev/null || true)"
    if [ -n "$BARE_SECRET" ]; then
        echo "$BARE_SECRET" >&2
        die "secret-like pattern matched in bare export"
    fi
    echo "export-public: wrote bare repo $DEST_ABS ($BARE_COUNT files, source files=$FILE_COUNT, ${SIZE_KB} KiB)"
else
    if [ -d "$DEST_ABS" ]; then
        rmdir "$DEST_ABS" 2>/dev/null || die "destination exists and is not empty: $DEST_ABS"
    fi
    mv "$STAGE" "$DEST_ABS"
    STAGE=""
    echo "export-public: wrote directory $DEST_ABS ($FILE_COUNT files, ${SIZE_KB} KiB)"
fi

echo "export-public: secret scan: 0 hits; forbidden paths: 0; personal-path warnings: $PERSONAL_COUNT"
