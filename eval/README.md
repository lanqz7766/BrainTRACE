# VLM inference adapters

| File | Scope |
|---|---|
| `vlm_eval_api.py` | Single-turn OpenAI / Anthropic / Google inputs |
| `vlm_eval_qwen.py` | Single-turn Qwen2.5-VL / Qwen3-VL via vLLM |
| `benchmark_inputs.py` | Shared Parquet/JSONL input, metadata and rendered-image resolution |
| `chain_inference_wrapper.py` | Historical case-reasoning wrapper; legacy question-path JSONL only |

For the supported render/infer/score entry point, use the
[single-turn runner](../reproduction/README.md). It passes the metadata sidecar
automatically, selects the same subset for all phases, and defaults to closed
scoring. The direct adapters below remain useful for custom workflows.

## Single-turn input contract

Both single-turn adapters read released `data/test.parquet`, equivalent flat
JSONL, or historical JSONL containing `question_path` (relative to `--root`).
Parquet/flat JSONL requires `--metadata-file` with the matching model-visible
metadata. The bundled `reproduction/metadata_v1.0.3.jsonl` covers 6,853
single-turn rows; 70 case-reasoning rows are explicitly excluded. See the
[metadata provenance and historical settings](../docs/OPEN_WEIGHT_ADAPTERS.md).

The current Parquet question/options remain authoritative. Labels, reference
answers and rubrics are not included in the prompt. `image_relpaths` can contain
a directory or individual files, relative to the dataset root; `--images-root`
accepts either that root or its `images/` subdirectory. PNGs must first be
rendered following the [rendering guide](../reproduction/README.md).

Predictions are written to
`<out-dir>/<template>/<item_id>.output.json`, with `item_id` and `raw_output`
plus image paths/count and available runtime information. The public scorer
reads these recursively. `--skip-existing` skips completed output files; use
separate directories when inputs or settings change.

## API example

```bash
python eval/vlm_eval_api.py \
  --model gpt-5.4 --provider openai \
  --sample-file ./braintrace_dataset/data/test.parquet \
  --metadata-file reproduction/metadata_v1.0.3.jsonl \
  --images-root ./braintrace_dataset/images \
  --out-dir ./outputs/gpt-5.4/main_outputs \
  --max-tokens 2048 --reasoning-effort medium --parallel 4 \
  --max-items 3 --dry-run
```

Dry-run writes all prepared prompts and image paths to `input_manifest.jsonl`.
It does not call an API or require credentials. Remove `--dry-run` and
`--max-items` for a full single-turn run. Set the relevant API key when running
inference. Use `--template L4.5` for RSP only. The API adapter defaults to an
image cap of 16, subject to provider limits; this is not the historical Qwen cap.

## Open-weight models

The [Qwen guide](../docs/OPEN_WEIGHT_ADAPTERS.md) gives the recovered settings,
local dry-run command, metadata boundaries and saved RSP predictions/scoring.
vLLM/Transformers are optional for dry-run and required only for model inference.
Other model families and native-volume models still need their own adapters;
the Qwen adapter does not claim support for them.

## Case reasoning

The existing `chain_inference_wrapper.py` consumes historical JSONL records
with `question_path` and backend question assets. It does **not** read released
Parquet directly. It orchestrates six step calls; it does not maintain a model
conversation across those calls. The earlier Parquet example and conversational
state claim were incorrect. The single-turn fixes here do not modify that
case-evaluation protocol.

## Local checks

```bash
python -m unittest discover -s tests -v
```

This checks input parsing, target exclusion, stale metadata rejection, TP/slice
ordering, image capping, missing-file errors, legacy JSONL and message order.
No model inference or LLM judge is involved.
