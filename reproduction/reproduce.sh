#!/usr/bin/env bash
# BrainTRACE single-turn runner: select -> render -> infer -> score.
set -euo pipefail

usage() {
  cat <<'HELP'
Usage: bash reproduction/reproduce.sh MODEL [options]

Single-turn broadQA / 3D only; case reasoning is not run by this entry point.
Paths supplied on the command line are relative to the caller's directory.

  --dataset DIR           Dataset root containing data/test.parquet
  --metadata-file FILE    Matching sidecar (default: bundled v1.0.3 metadata)
  --mr-rate DIR           MR-RATE root (default: ./mr_rate)
  --out DIR               Output base; writes DIR/MODEL (default: ./outputs)
  --mode closed|open|all  Selected answer types and scoring (default: closed)
  --track broadQA|3D|all  Track filter (default: all)
  --template L4.5         Optional template filter (dots or underscores)
  --item-prefix PREFIX    Optional item ID prefix, e.g. bulk_v1_
  --max-items N           First N items after all filters, in dataset order
  --dry-run               Inspect existing PNGs and write input_manifest.jsonl;
                          no rendering, inference or scoring; no credentials
  --skip-render           Use already rendered PNGs (missing inputs fail)
  --render-only           Render the selected subset, then stop
  --score-only            Score existing predictions; no rendering or inference
  --predictions PATH      Predictions JSONL/directory (score-only only)
  --max-images N          Image cap; REQUIRED for Qwen inference/dry-run
  --max-tokens N          Output token budget (default: 2048)
  --parallel N            API concurrency (default: 4)
  --reasoning-effort NAME API reasoning effort, e.g. medium (optional)
  --max-model-len N       Qwen context length (default: 8192)
  --gpu-mem-util FLOAT    Qwen GPU memory utilization (default: 0.85)
  --tensor-parallel N     Qwen tensor parallel size (default: 1)
  --image-selection-file FILE  Qwen historical PNG selection (optional)
  --judge-model NAME     Open/all scoring judge (default: gpt-4o-mini-2024-07-18)
  -h, --help              Show this help

Supported inference: gpt-*, claude-*, gemini-*,
Qwen/Qwen2.5-VL-* and Qwen/Qwen3-VL-*.
Open/all scoring calls an LLM judge and requires its API credentials.
Use a new output base when changing the selected subset or run settings.
HELP
}
fail() { echo "[reproduce] ERROR: $*" >&2; exit 2; }
[[ $# -gt 0 ]] || { usage; exit 2; }
[[ "$1" != --help && "$1" != -h ]] || { usage; exit 0; }
MODEL="$1"; shift
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATASET="./braintrace_dataset"; MR_RATE="./mr_rate"; OUT_BASE="./outputs"
METADATA="${REPO_ROOT}/reproduction/metadata_v1.0.3.jsonl"
MODE=closed; TRACK=all; TEMPLATE=""; ITEM_PREFIX=""; MAX_ITEMS=""
DRY_RUN=0; SKIP_RENDER=0; RENDER_ONLY=0; SCORE_ONLY=0; PREDICTIONS=""
MAX_IMAGES=""; MAX_TOKENS=2048; PARALLEL=4; REASONING=""
MAX_MODEL_LEN=8192; GPU_MEM=0.85; TP=1; IMAGE_SELECTION=""
JUDGE_MODEL=gpt-4o-mini-2024-07-18
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift; continue ;;
    --skip-render) SKIP_RENDER=1; shift; continue ;;
    --render-only) RENDER_ONLY=1; shift; continue ;;
    --score-only) SCORE_ONLY=1; shift; continue ;;
    --help|-h) usage; exit 0 ;;
  esac
  [[ $# -ge 2 && "$2" != --* ]] || fail "missing value for $1"
  case "$1" in
    --dataset) DATASET="$2" ;;
    --metadata-file) METADATA="$2" ;;
    --mr-rate) MR_RATE="$2" ;;
    --out) OUT_BASE="$2" ;;
    --mode) MODE="$2" ;;
    --track) TRACK="$2" ;;
    --template) TEMPLATE="$2" ;;
    --item-prefix) ITEM_PREFIX="$2" ;;
    --max-items) MAX_ITEMS="$2" ;;
    --predictions) PREDICTIONS="$2" ;;
    --max-images) MAX_IMAGES="$2" ;;
    --max-tokens) MAX_TOKENS="$2" ;;
    --parallel) PARALLEL="$2" ;;
    --reasoning-effort) REASONING="$2" ;;
    --max-model-len) MAX_MODEL_LEN="$2" ;;
    --gpu-mem-util) GPU_MEM="$2" ;;
    --tensor-parallel) TP="$2" ;;
    --image-selection-file) IMAGE_SELECTION="$2" ;;
    --judge-model) JUDGE_MODEL="$2" ;;
    *) fail "unknown flag: $1" ;;
  esac
  shift 2
done
[[ "$MODE" == closed || "$MODE" == open || "$MODE" == all ]] || fail "invalid --mode: $MODE"
[[ "$TRACK" == broadQA || "$TRACK" == 3D || "$TRACK" == all ]] || fail "invalid --track: $TRACK"
(( DRY_RUN + RENDER_ONLY + SCORE_ONLY <= 1 )) || fail "dry-run, render-only and score-only are mutually exclusive"
(( ! (SKIP_RENDER && RENDER_ONLY) )) || fail "render-only conflicts with skip-render"
[[ -z "$PREDICTIONS" || "$SCORE_ONLY" == 1 ]] || fail "--predictions requires --score-only"
[[ -z "$MAX_ITEMS" || "$MAX_ITEMS" =~ ^[1-9][0-9]*$ ]] || fail "--max-items must be positive"
[[ -z "$MAX_IMAGES" || "$MAX_IMAGES" =~ ^[1-9][0-9]*$ ]] || fail "--max-images must be positive"

BACKEND=""; PROVIDER=""
if (( ! SCORE_ONLY && ! RENDER_ONLY )); then
  case "$MODEL" in
    Qwen/Qwen2.5-VL-*|Qwen/Qwen3-VL-*) BACKEND=qwen ;;
    gpt-*) BACKEND=api; PROVIDER=openai ;;
    claude-*) BACKEND=api; PROVIDER=anthropic ;;
    gemini-*) BACKEND=api; PROVIDER=google ;;
    *) fail "unsupported inference model: $MODEL; use --score-only for external predictions" ;;
  esac
  [[ "$BACKEND" != qwen || -n "$MAX_IMAGES" ]] || fail "Qwen requires explicit --max-images; see docs/OPEN_WEIGHT_ADAPTERS.md"
  [[ "$BACKEND" != qwen || -z "$REASONING" ]] || fail "--reasoning-effort is API-only"
  [[ "$BACKEND" != api || -z "$IMAGE_SELECTION" ]] || fail "--image-selection-file is Qwen-only"
fi

OUT_DIR="${OUT_BASE}/${MODEL}"
# Resolve user paths before adapters apply their own --root convention.
mkdir -p "$OUT_DIR"
OUT_DIR="$(cd "$OUT_DIR" && pwd)"
DATASET="$(cd "$DATASET" && pwd)"
SAMPLE_ROOT="${OUT_DIR}/selected_dataset"
python3 - "$DATASET" "$SAMPLE_ROOT" "$MODE" "$TRACK" "$TEMPLATE" "$ITEM_PREFIX" "$MAX_ITEMS" <<'PY'
import sys
from pathlib import Path
import pyarrow.parquet as pq
source, target, mode, track, template, prefix, limit = sys.argv[1:]
table = pq.read_table(Path(source)/'data/test.parquet')
indices = []
for i, row in enumerate(table.to_pylist()):
    if row['track'] not in ('broadQA', '3D'):
        continue
    if mode != 'all' and row['answer_type'] != {'closed':'closed_form', 'open':'open_ended'}[mode]:
        continue
    if track != 'all' and row['track'] != track:
        continue
    if template and row['template'].replace('.', '_') != template.replace('.', '_'):
        continue
    if prefix and not row['item_id'].startswith(prefix):
        continue
    indices.append(i)
    if limit and len(indices) >= int(limit):
        break
if not indices:
    raise SystemExit('[reproduce] ERROR: no single-turn items match the requested filters')
out = Path(target)/'data/test.parquet'
out.parent.mkdir(parents=True, exist_ok=True)
pq.write_table(table.take(indices), out)
print(f'[reproduce] selected {len(indices)} single-turn {mode} items -> {out}')
PY

if (( ! SCORE_ONLY && ! DRY_RUN && ! SKIP_RENDER )); then
  # Check every selected item; one existing PNG is not evidence of a complete render.
  python3 "${REPO_ROOT}/reproduction/render_images.py" \
    --dataset "$SAMPLE_ROOT" --mr-rate-root "$MR_RATE" \
    --out-root "$DATASET" --only-missing
fi
(( ! RENDER_ONLY )) || exit 0

if (( ! SCORE_ONLY )); then
  COMMON=(--model "$MODEL" --sample-file "${SAMPLE_ROOT}/data/test.parquet"
          --metadata-file "$METADATA" --images-root "${DATASET}/images"
          --out-dir "${OUT_DIR}/main_outputs" --max-tokens "$MAX_TOKENS")
  [[ -z "$MAX_IMAGES" ]] || COMMON+=(--max-images "$MAX_IMAGES")
  if (( DRY_RUN )); then COMMON+=(--dry-run); else COMMON+=(--skip-existing); fi
  if [[ "$BACKEND" == qwen ]]; then
    EXTRA=(--max-model-len "$MAX_MODEL_LEN" --gpu-mem-util "$GPU_MEM" --tensor-parallel "$TP")
    [[ -z "$IMAGE_SELECTION" ]] || EXTRA+=(--image-selection-file "$IMAGE_SELECTION")
    python3 "${REPO_ROOT}/eval/vlm_eval_qwen.py" "${COMMON[@]}" "${EXTRA[@]}"
  else
    EXTRA=(--provider "$PROVIDER" --parallel "$PARALLEL")
    [[ -z "$REASONING" ]] || EXTRA+=(--reasoning-effort "$REASONING")
    python3 "${REPO_ROOT}/eval/vlm_eval_api.py" "${COMMON[@]}" "${EXTRA[@]}"
  fi
fi
if (( DRY_RUN )); then
  echo "[reproduce] dry-run complete: ${OUT_DIR}/main_outputs/input_manifest.jsonl"
  exit 0
fi

if [[ -z "$PREDICTIONS" ]]; then
  PREDICTIONS="${OUT_DIR}/main_outputs"
fi
[[ -e "$PREDICTIONS" ]] || fail "predictions not found: $PREDICTIONS"
python3 "${REPO_ROOT}/scoring/score.py" \
  --dataset "$SAMPLE_ROOT" --predictions "$PREDICTIONS" \
  --out-dir "${OUT_DIR}/scores" --mode "$MODE" --judge-model "$JUDGE_MODEL"
echo "[reproduce] done: ${OUT_DIR}/scores/summary.json (single-turn only)"
