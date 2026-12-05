#!/usr/bin/env bash
# Fetch MotionLab (https://github.com/Diouo/MotionLab.git) at the pinned commit and apply the EventWeaver patch.
# The checkout goes to third_party_src/MotionLab (or $EVENTWEAVER_MOTIONLAB_ROOT). MOTIONLAB_URL overrides the source.
set -euo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
DEST=${EVENTWEAVER_MOTIONLAB_ROOT:-$REPO/third_party_src/MotionLab}
URL=${MOTIONLAB_URL:-https://github.com/Diouo/MotionLab.git}
PIN=8b2f7b35ae57bb0a7ef5985e6479148f5adcb11d
PATCH=$REPO/third_party/motionlab/eventweaver_motionlab.patch
if [ -e "$DEST" ]; then
  echo "$DEST already exists; remove it to fetch again" >&2
  exit 1
fi
mkdir -p "$(dirname "$DEST")"
git clone --quiet "$URL" "$DEST"
git -C "$DEST" checkout --quiet --detach "$PIN"
git -C "$DEST" apply -p1 "$PATCH"
echo "MotionLab $PIN with the EventWeaver patch is at $DEST"
