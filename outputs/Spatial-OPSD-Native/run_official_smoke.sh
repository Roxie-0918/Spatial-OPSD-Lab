#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 3 ]]; then
    printf '%s\n' 'Usage: bash run_official_smoke.sh UPSTREAM_REPO LOCAL_STUDENT_MODEL NEW_OUTPUT_DIR' >&2
    exit 2
fi
package_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
upstream_root="$(cd -- "$1" && pwd)"
student_root="$(cd -- "$2" && pwd)"
output_root="$(realpath -m -- "$3")"
if [[ -e "$output_root" ]]; then
    printf 'Output already exists: %s\n' "$output_root" >&2
    exit 2
fi
if [[ -e "$upstream_root/.git" ]]; then
    revision="$(git -C "$upstream_root" rev-parse HEAD)"
else
    revision="$(<"$upstream_root/UPSTREAM_REVISION")"
fi
printf 'Official revision: %s\n' "$revision"

# The official loader resolves image paths from this working directory.
cd -- "$package_root/geometry-data"
STUDENT_MODEL="$student_root" \
TEACHER_MODEL="$student_root" \
DATA_PATH="$PWD/smoke.jsonl" \
OUTPUT_DIR="$output_root" \
EPOCHS=1 \
TRAIN_BATCH_SIZE=2 \
MICRO_TRAIN_BATCH_SIZE=1 \
ROLLOUT_BATCH_SIZE=2 \
bash "$upstream_root/scripts/train_opsd.sh"
