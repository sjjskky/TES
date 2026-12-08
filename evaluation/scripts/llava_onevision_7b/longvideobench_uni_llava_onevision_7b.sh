#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
FRAMES="${1:-16}"
if (( $# > 0 )); then shift; fi
cd "$ROOT"
exec "${PYTHON:-python}" evaluation/run_paper_eval.py --dataset longvideobench --model llava_onevision --method uniform --frames "$FRAMES" "$@"
