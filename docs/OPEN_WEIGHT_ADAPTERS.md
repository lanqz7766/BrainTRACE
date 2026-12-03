# Qwen input and runtime reproduction

`eval/vlm_eval_qwen.py` supports Qwen2.5-VL and Qwen3-VL through vLLM.
It restores the original system instruction, metadata text formatting,
image-before-text message order, tokenizer chat-template call, and sampling
settings. It accepts released Parquet and historical question-path JSONL.
The model weights and vLLM are loaded only when `--dry-run` is absent.

The [single-turn runner](../reproduction/README.md) invokes this adapter directly
and passes the matching metadata automatically. Qwen runs through that entry
point require an explicit image cap.

## Released Parquet inputs

Render the dataset using `reproduction/render_images.py`. Then inspect the
complete prompt and PNG list before running inference:

```bash
python eval/vlm_eval_qwen.py \
  --model Qwen/Qwen3-VL-8B-Instruct \
  --sample-file ./braintrace_dataset/data/test.parquet \
  --metadata-file reproduction/metadata_v1.0.3.jsonl \
  --images-root ./braintrace_dataset/images \
  --template L4.5 --item-prefix bulk_v1_ \
  --max-images 6 --max-tokens 2048 --max-model-len 8192 \
  --out-dir ./outputs/qwen3-rsp-broad --dry-run
```

The dry run writes `input_manifest.jsonl` (system instruction, full user text,
ordered paths, image count and metadata provenance) and `run_config.json`.
It requires no model download, GPU or API credentials. Remove `--dry-run` to
run inference. Use separate output directories for different configurations.
`--revision` can pin future model/tokenizer versions; the historical runs did
not record immutable revisions, so none is claimed here.

The new adapter's default cap is 6; set it explicitly for other tracks.
Images are ordered by shown timepoint, modality, plane and numeric slice index.
A rounded `linspace` cap is applied to the already rendered PNG list. No new
MRI slices are selected. Both the dataset root and its `images/` directory are
accepted. Missing files and unmappable filenames raise errors instead of
silently reducing the evaluation set.

## Recovered historical settings

The following evidence was recovered from the original adapters, launch scripts,
engine logs and per-item output records. The API example's 16-image cap is **not**
the historical Qwen configuration. BroadQA and 3D were separate runs.

| Partition | Recovered image settings | Context / GPU memory | Evidence |
|---|---|---|---|
| broadQA, April 21 | cap 6 | 8192 / 0.85 | Both engine logs; RSP outputs have 4 or 6 images |
| 3D v1, April 23/25 | initial cap 48, later cap 24 | 32768 / 0.88 | Both logs contain both configurations; retained RSP outputs have 2 items at 48, 8 at 24 |
| 3D v2, April 30 | cap 24 | 32768 / 0.88 | Launch scripts/configs and all 36 RSP output records |

Shared settings: bfloat16, tensor parallel 1, temperature 0, top_p 1,
SamplingParams seed 42. Engine logs record vLLM 0.19.1 and engine seed 0.
The original adapters use `AutoProcessor.from_pretrained` and
`processor.tokenizer.apply_chat_template(..., tokenize=False,
add_generation_prompt=True)`, with no explicit min/max pixel override.
Do not assume a current Transformers/processor version is identical to the
historical one; its exact package version/model commit was not recovered.

The full-run launcher specifies 2048 output tokens; the earlier Qwen2.5 pilot
used 256. The Qwen3/3D adapter default is 2048. These are source/configuration
evidence, not per-output recorded decoding parameters. The recovered full-run
records do not contain max_tokens, so a single uniform historical token budget
cannot be asserted for every item. The new adapter defaults to 2048 and writes
the actual supplied flags and runtime package versions for new runs.

### Mixed historical inputs

Qwen2.5's full directory reused earlier pilot predictions. For **17 of its 97
broadQA RSP items**, the recorded PNGs come from the pilot cache, with
modality-major names such as `swi_TP0_axial.png`. Qwen3 used canonical PNGs for
those items. This changes the selected image order/content under the same cap.
The historical results therefore cannot be recreated simply by imposing one
cap on newly rendered inputs for both models.

Each model's exact recorded RSP PNG basenames/order are retained in
`reproduction/original_predictions/<model>/rsp_image_selection.jsonl`.
`--image-selection-file` can replay this order when the corresponding historical
PNGs exist under the supplied item's image paths. It fails if a named image is
missing or the requested cap is too small. It does not translate pilot cache
names into supposedly equivalent newly rendered images. Original MRI/PNG files
are not included in this repository.

For the current released dataset, use the standardized ordering above and label
new results by dataset version and input manifest. This is distinct from
rescoring the existing historical predictions.

## Metadata provenance

`reproduction/metadata_v1.0.3.jsonl` covers all **6,853 single-turn rows**:

- **6,668** retain the original `model_text_input.shown_metadata`, matched by
  item ID, patient, studies and question. Prompt text uses the current Parquet
  question/options; answers and rubrics are never model inputs.
- **185** replacement/reworded items use only the current released patient ID,
  TP labels/count and relative days. They are explicitly marked
  `released_core_metadata_changed_item`. Old lesion hints/demographics are not
  copied from removed questions. This is a current-input fallback, **not a
  recovery of historical metadata for those new questions**.

All **143 RSP items** have original metadata, including age bucket, sex and
`tumor_context_flag` where present. The exact original key for timing is
`shown_relative_days_from_first_tp`; the Parquet column is `shown_relative_days`.
Insertion order is preserved because metadata is rendered into plain text.

The loader verifies item identity, study list, question and options against the
sidecar. Changed datasets require a matching regenerated sidecar, rather than
silently using stale hints. It only accepts the documented model-visible fields;
`gt_value`, reference answers, rubrics and backend authoring notes are excluded.
The 70 case-reasoning rows require their separate driver and are not counted as
single-turn inputs.

## RSP score verification (no inference)

The recovered predictions cover 97 broadQA + 46 3D items for each model.
Using v1.0.3's 143 RSP rows and the public closed-form scorer:

| Model | broadQA | 3D | All RSP | Paper |
|---|---:|---:|---:|---:|
| Qwen2.5-VL-7B | 37/97 | 18/46 | **55/143 = 38.4615%** | **38.5%** |
| Qwen3-VL-8B | 28/97 | 9/46 | **37/143 = 25.8741%** | **25.9%** |

```bash
python reproduction/rescore_rsp.py \
  --dataset ./braintrace_dataset \
  --predictions reproduction/original_predictions/qwen25vl_7b/rsp.jsonl \
  --output ./qwen25_rsp_score.json
python reproduction/rescore_rsp.py \
  --dataset ./braintrace_dataset \
  --predictions reproduction/original_predictions/qwen3vl_8b/rsp.jsonl \
  --output ./qwen3_rsp_score.json
```

These commands rescore saved outputs only. They do not demonstrate a fresh
end-to-end model rerun or isolate how much each input difference contributed
to the issue reporter's lower scores. `reproduction/leaderboard_runs.csv` is
an older cost/summary ledger, not a complete per-partition runtime lockfile.
