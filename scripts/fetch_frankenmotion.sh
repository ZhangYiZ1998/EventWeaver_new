#!/usr/bin/env bash
# Fetch FrankenMotion (https://github.com/Coral79/FrankenMotion-Code) at the pinned commit, unmodified; the annotation-
# substitution experiment (experiments/frankenmotion_substitution) wraps it without changing its source.
# FrankenMotion is licensed for non-commercial research only (see LICENSE in the checkout).
# The checkout goes to third_party_src/FrankenMotion (or $EVENTWEAVER_FRANKENMOTION_ROOT). FRANKENMOTION_URL overrides the source.
set -euo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
DEST=${EVENTWEAVER_FRANKENMOTION_ROOT:-$REPO/third_party_src/FrankenMotion}
URL=${FRANKENMOTION_URL:-https://github.com/Coral79/FrankenMotion-Code.git}
PIN=6ea7d9d5b9b1b76eb0cda74fa78450d5d531d63b
if [ -e "$DEST" ]; then
  echo "$DEST already exists; remove it to fetch again" >&2
  exit 1
fi
mkdir -p "$(dirname "$DEST")"
git clone --quiet "$URL" "$DEST"
git -C "$DEST" checkout --quiet --detach "$PIN"
echo "FrankenMotion $PIN is at $DEST"
