# `reproduction/` — Render inputs and run single-turn evaluation

## Files

| File | Purpose |
|---|---|
| `render_images.py` | Reads BrainTRACE per-item metadata from `data/test.parquet`, pulls the corresponding MR-RATE study/series/timepoints, applies the per-item `slice_selection_rule`, and writes deterministic PNG mosaics to the canonical `image_relpaths[0]` directory and (for the 3D track) a `.npy` volume to the canonical `volume_relpath`. |
| `render_volume_utils.py` | Volume-stack builder used by `render_images.py` for the 3D track. |
| `reproduce.sh` | Selects single-turn items and runs render → infer → score, or dry-run / score-only. |
| `leaderboard_runs.csv` | Historical cost/summary ledger; see the recovered Qwen settings for partition-specific details. |

## Rendering imagery from MR-RATE

Imagery is **not** redistributed with the dataset. You must obtain MR-RATE
yourself (see `../DUA_NOTICE.md` and the [MR-RATE HF page](https://huggingface.co/datasets/Forithmus/MR-RATE)).

After downloading MR-RATE locally (e.g. to `./mr_rate`):

```bash
python reproduction/render_images.py \
  --dataset      ./braintrace_dataset \
  --mr-rate-root ./mr_rate \
  --out-root     ./braintrace_dataset
```

The renderer walks every row of `data/test.parquet`, opens the upstream
NIfTI files under
`<mr-rate-root>/<patient_id_anon>/<study_uid>/image_center_coreg/*.nii.gz`
(or `images_coreg_optional/`), applies the per-item `slice_selection_rule`,
and writes the rendered evidence to the canonical paths recorded in the
parquet:

```
braintrace_dataset/
├── data/test.parquet
├── images/
│   ├── broadQA/<template>/<item_id>/<basename>_<plane>.png
│   ├── 3D/<template>/<item_id>/<basename>_axial_slice_<NN>.png
│   └── clinical_reasoning_QA/case_reasoning/<item_id>/TP{i}_<modality>_axial-<tag>.png
└── volumes/
    └── 3D/<item_id>/volume.npy             (3D-track items only)
```

Useful flags:

| Flag | Default | Notes |
|---|---|---|
| `--limit N` | `0` (all 6,923) | Smoke-test fewer items. |
| `--workers N` | `4` | Render thread pool size. |
| `--shard-idx i --n-shards N` | `0 / 1` | Distribute across N parallel workers; each worker processes the subset where `blake2b(item_id) % N == i`. |
| `--only-missing` | off | Skip items whose target PNGs already exist on disk. |
| `--manifest` | off | After rendering, write `<out-root>/_manifest.sha256`. |

If `--mr-rate-root` does not exist or contains no patient subdirectories,
the renderer fails fast with a pointer to the upstream DUA page rather than
silently producing a partial benchmark.

The renderer is deterministic given the same MR-RATE snapshot: per-slice
intensity windowing uses the 1st / 99th percentile of strictly-positive
voxels, slices are rotated `np.rot90(...)`, then thumbnailed to ≤512×512 with
PIL's LANCZOS filter and saved with `optimize=True`. Verify a fresh render
with `--manifest` and diff against the shard hashes recorded in the
render manifest from a previous run.

Slice-selection logic and per-template image budget are implemented in
`render_images.py` and summarized above.

### Recovering the source-cohort scope

The released dataset card ships two cohort manifests
(`braintrace_dataset/cohort/braintrace_cohort_patients_1778.csv` and
`braintrace_cohort_studies_7299.csv`) that map BrainTRACE items back to
MR-RATE pseudonymous identifiers. If you only want to download the studies
needed to render BrainTRACE evidence, scope your MR-RATE pull to the 1,778
`patient_uid` values (or the 7,299 `(patient_uid, study_uid)` pairs)
listed in those manifests.

## Single-turn runner

`reproduce.sh` supports **single-turn broadQA and 3D** through the API or Qwen
adapter. The 70 case-reasoning rows are excluded; the legacy chain wrapper is
not invoked. Closed-form questions/scoring are the default. `--mode open` or
`--mode all` explicitly enables open-ended questions and LLM-judge scoring.

### Inspect inputs without inference

After rendering the requested PNGs, run:

```bash
bash reproduction/reproduce.sh gpt-5.4 \
  --dataset ./braintrace_dataset --dry-run --max-items 3

bash reproduction/reproduce.sh Qwen/Qwen3-VL-8B-Instruct \
  --dataset ./braintrace_dataset --template L4.5 --track broadQA \
  --max-images 6 --max-items 3 --dry-run
```

The bundled `metadata_v1.0.3.jsonl` is passed automatically. Override it with
`--metadata-file` for a different matching dataset. These commands need no API
key, GPU or model download; they do need the rendered PNGs. They write the full
system/user text and ordered image paths to
`outputs/<model>/main_outputs/input_manifest.jsonl`. Dry-run never renders,
infers or scores; a missing input is an error, not a skipped question.

### Run a supported single-turn evaluation

```bash
# Uses existing rendered PNGs; calls the selected API and scores closed questions.
bash reproduction/reproduce.sh gpt-5.4 \
  --dataset ./braintrace_dataset --skip-render --max-items 3 \
  --reasoning-effort medium

# Qwen requires vLLM, compatible Transformers/model weights, and a suitable GPU.
bash reproduction/reproduce.sh Qwen/Qwen3-VL-8B-Instruct \
  --dataset ./braintrace_dataset --skip-render \
  --template L4.5 --track broadQA --max-images 6
```

Remove `--skip-render` and supply `--mr-rate ./mr_rate` to render the selected
items first. Rendering always checks the selected set with `--only-missing`;
one existing PNG no longer makes the script assume every item is rendered.
Use `--render-only` to stop after rendering. Selection does not alter MRI slice
rules or the source Parquet.

For 3D, specify the desired image budget and context explicitly, for example
`--track 3D --max-images 24 --max-model-len 32768 --gpu-mem-util 0.88`.
This is a current-input configuration, not a claim that every historical run
used those settings. See [historical Qwen configurations](../docs/OPEN_WEIGHT_ADAPTERS.md)
for the 6/48/24 caps, pilot reuse and exact recorded RSP image lists.

### Score existing predictions without rendering or inference

```bash
# A self-contained 143-item RSP scoring check; no MRI, GPU, API key or judge.
bash reproduction/reproduce.sh qwen25-saved \
  --dataset ./braintrace_dataset --template L4.5 --score-only \
  --predictions reproduction/original_predictions/qwen25vl_7b/rsp.jsonl

bash reproduction/reproduce.sh qwen3-saved \
  --dataset ./braintrace_dataset --template L4.5 --score-only \
  --predictions reproduction/original_predictions/qwen3vl_8b/rsp.jsonl
```

Expected counts are 97 broadQA + 46 3D. Qwen2.5 scores 37/97 + 18/46 =
**55/143 (38.5%)**; Qwen3 scores 28/97 + 9/46 = **37/143 (25.9%)**.
The unified scorer reports per-track results in `scores/summary.json`;
`rescore_rsp.py` additionally reports the pooled percentage directly.

Without `--predictions`, score-only uses `outputs/<model>/main_outputs`.
Use the same filters as the inference run. Partial prediction coverage is
reported by the scorer; missing predictions are excluded by the existing
scoring contract, not counted as successful evaluations.

### Selection, output paths and costs

- `--mode closed|open|all` chooses answer types; default `closed` never calls a judge.
- `--track broadQA|3D|all`, `--template L4.5`, `--item-prefix bulk_v1_`, and
  `--max-items N` select items before any phase. No matching items is an error.
- The identical subset is written to
  `<out-base>/<model>/selected_dataset/data/test.parquet` and used by rendering,
  inference and scoring. The original dataset stays unchanged.
- `--out DIR` sets the **base** directory; model names with a slash create nested
  directories, e.g. `DIR/Qwen/Qwen3-VL-8B-Instruct/`. Supply a new base when
  changing filters or settings; normal inference skips existing prediction files.
- Paths are relative to the caller's working directory. The script itself can
  be invoked by absolute path from outside the repository.
- Open/all scoring uses the specified `--judge-model` and its API credentials.
  API inference also needs that provider's credentials. Dry-run and closed
  score-only do neither.
- `--dry-run`, `--render-only`, and `--score-only` are mutually exclusive.
  `--image-selection-file` is optional for Qwen historical replay; required
  historical PNGs must actually exist. `bash reproduction/reproduce.sh --help`
  lists the supported options.

## Cost & historical settings

`leaderboard_runs.csv` is an older cost/summary ledger, not a complete runtime
lockfile. Use the [Qwen guide](../docs/OPEN_WEIGHT_ADAPTERS.md) for recovered
partition-specific settings and their evidence limits. Model inference was not
rerun as part of the local input/entry-point repair; saved-output rescoring is
distinct from fresh end-to-end inference reproduction.
