<h1 align="center">BrainTRACE</h1>

<p align="center"><strong>Tracing Longitudinal, Multimodal, and Volumetric Evidence<br>in Brain MRI Clinical Reasoning</strong></p>

<p align="center">
  <a href="https://openreview.net/forum?id=hXktXOmwp6"><img src="https://img.shields.io/badge/NeurIPS_2026-Accepted_%C2%B7_E%26D-2563eb?style=flat-square" alt="Accepted at NeurIPS 2026, Evaluations & Datasets Track"></a>
  <a href="https://huggingface.co/datasets/lanqz7766/BrainTRACE"><img src="https://img.shields.io/badge/%F0%9F%A4%97-Dataset-f5c451?style=flat-square" alt="Hugging Face dataset"></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/Code-Apache--2.0-64748b?style=flat-square" alt="Code license: Apache-2.0"></a>
</p>

<p align="center">
  Qizhen Lan<sup>*</sup> · Mengchen Fan<sup>*</sup> · Hang Zhang<sup>*</sup> · Jingwei Duan<br>
  Moule Lin · Jialin Chen · Baocheng Geng · Xiaoqian Jiang<sup>†</sup><br>
  <sub><sup>*</sup>Equal contribution · <sup>†</sup>Corresponding author: Xiaoqian Jiang<br>
  Contact: <a href="mailto:qizhen.lan@uth.tmc.edu">qizhen.lan@uth.tmc.edu</a></sub>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2610.06571">Paper / arXiv</a> ·
  <a href="https://openreview.net/forum?id=hXktXOmwp6">OpenReview</a> ·
  <a href="https://huggingface.co/datasets/lanqz7766/BrainTRACE">Dataset</a> ·
  <a href="#key-results">Results</a> · <a href="#get-started">Get started</a> · <a href="#citation">Citation</a>
</p>

**Accepted at NeurIPS 2026, Evaluations & Datasets Track (Poster).**

BrainTRACE benchmarks longitudinal, multimodal, and volumetric reasoning over brain MRI.

![BrainTRACE benchmark overview](docs/assets/braintrace-overview.png)

| Scored VQA instances | Longitudinal patients | MRI studies | Model configurations |
|:---:|:---:|:---:|:---:|
| **7,273** | **1,778** | **7,299** | **20** |

## Benchmark design

<p align="center">
  <a href="docs/assets/case-reasoning-example.png"><img src="docs/assets/case-reasoning-example.png" width="900" alt="Figure 2: longitudinal MRI case and task examples across five reasoning levels"></a><br>
  <sub>Figure 2 · Longitudinal case and task examples</sub>
</p>

<p align="center">
  <a href="docs/assets/benchmark-construction.png"><img src="docs/assets/benchmark-construction.png" width="900" alt="Figure 3: report-grounded benchmark construction pipeline, with 7,273 scored instances"></a><br>
  <sub>Figure 3 · Benchmark construction</sub>
</p>

## Benchmark coverage

<p align="center">
  <a href="docs/assets/benchmark-coverage.png"><img src="docs/assets/benchmark-coverage.png" width="40%" align="middle" alt="Task coverage across five reasoning levels and three evidence conditions"></a>
  <a href="docs/assets/cohort-diversity.png"><img src="docs/assets/cohort-diversity.png" width="56%" align="middle" alt="Cohort demographics, longitudinal depth, MRI sequence availability, and acquisition mix"></a>
</p>

## Key results

<p align="center">
  <a href="docs/assets/closed-form-results.png"><img src="docs/assets/closed-form-results.png" width="49%" align="top" alt="Paper Table 2: closed-form accuracy across all model configurations, including its caption and notes"></a>
  <a href="docs/assets/open-case-results.png"><img src="docs/assets/open-case-results.png" width="49%" align="top" alt="Paper Table 3: open-ended and case reasoning results, including the separate physician sanity-check note"></a>
</p>

<p align="center">
  <a href="docs/assets/case-reasoning-attrition.png"><img src="docs/assets/case-reasoning-attrition.png" width="400" alt="Figure 4: case reasoning attrition across six steps"></a>
</p>

[Full metrics and scoring details →](docs/RESULTS.md)

## Get started

Download the [benchmark metadata](https://huggingface.co/datasets/lanqz7766/BrainTRACE) and obtain [MR-RATE](https://huggingface.co/datasets/Forithmus/MR-RATE) under its Data Use Agreement. MRI imagery is not redistributed.

<details>
<summary><strong>Quickstart commands</strong></summary>

### 1. Install and download metadata

```bash
git clone https://github.com/lanqz7766/BrainTRACE.git
cd BrainTRACE
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python -c "from huggingface_hub import snapshot_download; snapshot_download('lanqz7766/BrainTRACE', repo_type='dataset', local_dir='./braintrace_dataset')"
```

### 2. Render MR-RATE inputs

Place MR-RATE under `./mr_rate` using the layout in the [rendering guide](reproduction/README.md).

```bash
python reproduction/render_images.py \
  --dataset ./braintrace_dataset \
  --mr-rate-root ./mr_rate \
  --out-root ./braintrace_dataset
```

### 3. Inspect inputs, then run a VLM

The single-turn entry point handles broadQA and 3D. Inspect three rendered
inputs first; this needs no API key or GPU:

```bash
bash reproduction/reproduce.sh gpt-5.4 \
  --dataset ./braintrace_dataset --dry-run --max-items 3
```

To run those items, set `OPENAI_API_KEY`, remove `--dry-run`, and add
`--skip-render --reasoning-effort medium`. The script then runs inference and
closed-form scoring. Remove `--max-items 3` for all single-turn closed-form
items. `--mode all` additionally includes open-ended items and paid judge calls.
Case reasoning is not run by this entry point.

See the [single-turn runner guide](reproduction/README.md) for Qwen commands,
filters and output paths; the [inference guide](eval/README.md) documents the
individual adapters. [Recovered Qwen settings](docs/OPEN_WEIGHT_ADAPTERS.md)
distinguish historical inputs from current-input runs.

### 4. Verify scoring with saved RSP predictions

This check needs the downloaded metadata, but no MRI, model inference or API key:

```bash
bash reproduction/reproduce.sh qwen25-saved \
  --dataset ./braintrace_dataset --template L4.5 --score-only \
  --predictions reproduction/original_predictions/qwen25vl_7b/rsp.jsonl
```

Expected: **37/97 broadQA + 18/46 3D = 55/143 (38.5%)**. Outputs are under
`outputs/qwen25-saved/scores/`. The [runner guide](reproduction/README.md) also
includes Qwen3 (37/143, 25.9%). This rescores original saved outputs; it does not
rerun the models. Full scoring details are in the [scoring guide](scoring/README.md).

</details>

**Documentation:** [Rendering](reproduction/README.md) · [Inference](eval/README.md) · [Scoring](scoring/README.md) · [Rubrics](docs/SCORING.md) · [Taxonomy](docs/TAXONOMY.md) · [Full results](docs/RESULTS.md) · [Run manifest](reproduction/leaderboard_runs.csv)

## Citation

```bibtex
@misc{lan2026braintrace,
  title         = {BrainTRACE: Tracing Longitudinal, Multimodal, and Volumetric Evidence in Brain MRI Clinical Reasoning},
  author        = {Lan, Qizhen and Fan, Mengchen and Zhang, Hang and Duan, Jingwei and Lin, Moule and Chen, Jialin and Geng, Baocheng and Jiang, Xiaoqian},
  year          = {2026},
  eprint        = {2610.06571},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2610.06571}
}
```

Dataset version: [`1.0.3`](https://huggingface.co/datasets/lanqz7766/BrainTRACE).

## License and contact

- **Code:** [Apache-2.0](LICENSE).
- **Benchmark metadata and task definitions:** CC-BY-NC-SA 4.0, as specified on the dataset card.
- **MR-RATE source imagery, reports, and imagery derivatives:** upstream access conditions and Data Use Agreement; see [DUA_NOTICE.md](DUA_NOTICE.md).

For bugs or clarification requests, open a [GitHub issue](https://github.com/lanqz7766/BrainTRACE/issues). Research enquiries: [qizhen.lan@uth.tmc.edu](mailto:qizhen.lan@uth.tmc.edu).
