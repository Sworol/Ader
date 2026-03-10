#!/usr/bin/env bash
set -euo pipefail

# Generic backup script: compress matched directories, upload with bypy,
# and optionally delete source directories after a verified upload.
#
# Example for this repo (pack vis but keep vis_v2):
# bash backup_and_upload.sh \
#   --source-dir /root/ADer/runs \
#   --include-glob "*vis*" \
#   --exclude-glob "*vis_v2*" \
#   --archive /root/runs_vis_backup_$(date +%F).tar.zst \
#   --remote-dir /backup \
#   --slice 4MB --retry 20 --timeout 900
#
# Delete sources only after successful upload:
# ...same args... --delete-after-upload

SOURCE_DIR=""
INCLUDE_GLOB="*"
EXCLUDE_GLOB=""
ARCHIVE=""
REMOTE_DIR="/backup"
SLICE="4MB"
RETRY="20"
TIMEOUT="900"
DELETE_AFTER_UPLOAD="false"
DRY_RUN="false"

log() { echo "[$(date '+%F %T')] $*"; }
die() { echo "ERROR: $*" >&2; exit 1; }

usage() {
  cat <<'EOF'
Usage:
  backup_and_upload.sh --source-dir DIR --archive FILE.tar.zst [options]

Required:
  --source-dir DIR         Source directory
  --archive FILE           Output archive path (recommend .tar.zst)

Optional:
  --include-glob GLOB      Include directory pattern (default: *)
  --exclude-glob GLOB      Exclude directory pattern (default: empty)
  --remote-dir DIR         Remote bypy path (default: /backup)
  --slice SIZE             bypy upload slice size (default: 4MB)
  --retry N                Retry count (default: 20)
  --timeout SEC            Timeout seconds (default: 900)
  --delete-after-upload    Delete matched source dirs after successful upload
  --dry-run                Show matched dirs only
  -h, --help               Show help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --source-dir) SOURCE_DIR="${2:-}"; shift 2 ;;
    --include-glob) INCLUDE_GLOB="${2:-}"; shift 2 ;;
    --exclude-glob) EXCLUDE_GLOB="${2:-}"; shift 2 ;;
    --archive) ARCHIVE="${2:-}"; shift 2 ;;
    --remote-dir) REMOTE_DIR="${2:-}"; shift 2 ;;
    --slice) SLICE="${2:-}"; shift 2 ;;
    --retry) RETRY="${2:-}"; shift 2 ;;
    --timeout) TIMEOUT="${2:-}"; shift 2 ;;
    --delete-after-upload) DELETE_AFTER_UPLOAD="true"; shift ;;
    --dry-run) DRY_RUN="true"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) die "Unknown argument: $1" ;;
  esac
done

[[ -n "$SOURCE_DIR" ]] || die "--source-dir is required"
[[ -n "$ARCHIVE" ]] || die "--archive is required"
[[ -d "$SOURCE_DIR" ]] || die "source dir not found: $SOURCE_DIR"
command -v bypy >/dev/null 2>&1 || die "bypy not found"
command -v zstd >/dev/null 2>&1 || die "zstd not found"

mapfile -d '' TARGETS < <(
  if [[ -n "$EXCLUDE_GLOB" ]]; then
    find "$SOURCE_DIR" -maxdepth 1 -mindepth 1 -type d -name "$INCLUDE_GLOB" ! -name "$EXCLUDE_GLOB" -print0
  else
    find "$SOURCE_DIR" -maxdepth 1 -mindepth 1 -type d -name "$INCLUDE_GLOB" -print0
  fi
)

[[ ${#TARGETS[@]} -gt 0 ]] || die "no matched directories"

log "Matched directories:"
for d in "${TARGETS[@]}"; do
  echo "  - $d"
done

if [[ "$DRY_RUN" == "true" ]]; then
  log "Dry run mode; no compression/upload executed."
  exit 0
fi

ARCHIVE_DIR="$(dirname "$ARCHIVE")"
mkdir -p "$ARCHIVE_DIR"

log "Compressing to: $ARCHIVE"
(
  cd /
  printf '%s\0' "${TARGETS[@]#/}" | tar --null -T - -I 'zstd -T0 -19' -cf "$ARCHIVE"
)

SHA_FILE="${ARCHIVE}.sha256"
sha256sum "$ARCHIVE" > "$SHA_FILE"
log "Archive size: $(du -h "$ARCHIVE" | awk '{print $1}')"
log "SHA256 file: $SHA_FILE"

log "Checking bypy auth..."
bypy info

log "Uploading archive to ${REMOTE_DIR%/}/"
bypy -f -r "$RETRY" -t "$TIMEOUT" -s "$SLICE" upload "$ARCHIVE" "${REMOTE_DIR%/}/"
log "Uploading checksum to ${REMOTE_DIR%/}/"
bypy -f -r "$RETRY" -t "$TIMEOUT" -s "$SLICE" upload "$SHA_FILE" "${REMOTE_DIR%/}/"

BASENAME="$(basename "$ARCHIVE")"
if bypy list "${REMOTE_DIR%/}/" | grep -F "$BASENAME" >/dev/null; then
  log "Remote file found: $BASENAME"
else
  die "upload may have failed: remote file not found"
fi

if [[ "$DELETE_AFTER_UPLOAD" == "true" ]]; then
  log "Deleting source directories after successful upload..."
  for d in "${TARGETS[@]}"; do
    rm -rf "$d"
    log "Deleted: $d"
  done
fi

log "Done."
