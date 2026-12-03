#!/usr/bin/env python3
"""Qwen2.5/3-VL vLLM adapter, recovered input/decoding contract.

Dry-run needs only the core data/image dependencies, not vLLM or model weights.
See docs/OPEN_WEIGHT_ADAPTERS.md for historical vs current-input provenance.
"""
from __future__ import annotations
import argparse
import importlib.metadata
import json
import time
from pathlib import Path
from benchmark_inputs import load_items, question_for_item, write_input_manifest
from vlm_eval_api import SYSTEM_INSTR, build_user_text, load_canonical_images


def build_messages(q, n_images):
    return [{'role': 'system', 'content': SYSTEM_INSTR},
            {'role': 'user', 'content': [{'type': 'image'} for _ in range(n_images)] +
             [{'type': 'text', 'text': build_user_text(q)}]}]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model', required=True)
    ap.add_argument('--sample-file', required=True)
    ap.add_argument('--metadata-file')
    ap.add_argument('--image-selection-file', help='Optional per-item historical PNG names, in recorded order')
    ap.add_argument('--images-root', required=True)
    ap.add_argument('--root', default=str(Path(__file__).resolve().parent.parent))
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--template')
    ap.add_argument('--item-prefix', help='Run one historical partition, e.g. threed_v2_')
    ap.add_argument('--max-items', type=int)
    ap.add_argument('--max-images', type=int, default=6)
    ap.add_argument('--max-tokens', type=int, default=2048)
    ap.add_argument('--max-model-len', type=int, default=8192)
    ap.add_argument('--temperature', type=float, default=0.0)
    ap.add_argument('--top-p', type=float, default=1.0)
    ap.add_argument('--seed', type=int, default=42, help='Sampling seed (engine seed separately recorded)')
    ap.add_argument('--engine-seed', type=int, default=0)
    ap.add_argument('--tensor-parallel', type=int, default=1)
    ap.add_argument('--gpu-mem-util', type=float, default=.85)
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--revision', help='Optional pinned model/tokenizer revision; historical runs did not pin one')
    ap.add_argument('--skip-existing', action='store_true')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()
    if args.batch_size < 1 or args.max_images < 1:
        ap.error('batch-size and max-images must be positive')
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    rows = load_items(args.sample_file, args.metadata_file, args.template, args.image_selection_file)
    if args.item_prefix:
        rows = [r for r in rows if r['item_id'].startswith(args.item_prefix)]
    if args.max_items is not None:
        rows = rows[:args.max_items]
    root = Path(args.root)
    image_root = Path(args.images_root)
    if not image_root.is_absolute():
        image_root = root / image_root
    work = []
    for row in rows:
        path = out / row['template'] / (row['item_id'] + '.output.json')
        if args.skip_existing and path.exists():
            continue
        q = question_for_item(row, root)
        images, paths = load_canonical_images(q, image_root, args.max_images)
        if not images:
            raise ValueError(f"{row['item_id']}: no images resolved")
        work.append((row, q, images, paths))
    write_input_manifest(out/'input_manifest.jsonl', work, SYSTEM_INSTR, build_user_text)
    config = vars(args).copy()
    config.update(dtype='bfloat16', content_order='images_then_text',
                  chat_template='tokenizer.apply_chat_template(add_generation_prompt=True)',
                  processor_pixel_overrides=None, n_prepared=len(work))
    (out/'run_config.json').write_text(json.dumps(config, indent=2)+'\n')
    if args.dry_run or not work:
        print(f"[dry-run] prepared {len(work)} inputs in {out}; no model loaded")
        return
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams
    config['packages'] = {k: importlib.metadata.version(k) for k in ('vllm','transformers','torch')}
    processor = AutoProcessor.from_pretrained(args.model, revision=args.revision, trust_remote_code=True)
    engine = LLM(model=args.model, revision=args.revision, tokenizer_revision=args.revision,
                 dtype='bfloat16', gpu_memory_utilization=args.gpu_mem_util,
                 max_model_len=args.max_model_len, tensor_parallel_size=args.tensor_parallel,
                 limit_mm_per_prompt={'image': args.max_images}, trust_remote_code=True,
                 seed=args.engine_seed)
    params = SamplingParams(temperature=args.temperature, top_p=args.top_p,
                            max_tokens=args.max_tokens, seed=args.seed)
    (out/'run_config.json').write_text(json.dumps(config, indent=2)+'\n')
    for start in range(0, len(work), args.batch_size):
        batch = work[start:start+args.batch_size]
        inputs = [{'prompt': processor.tokenizer.apply_chat_template(
                    build_messages(q, len(images)), tokenize=False, add_generation_prompt=True),
                   'multi_modal_data': {'image': images}} for row,q,images,paths in batch]
        t0 = time.time()
        predictions = engine.generate(inputs, params)
        for (row,q,images,paths), prediction in zip(batch, predictions):
            result = {'item_id': row['item_id'], 'template': row['template'],
                      'level': row.get('level'), 'raw_output': prediction.outputs[0].text,
                      'n_output_tokens': len(prediction.outputs[0].token_ids),
                      'n_images': len(images), 'image_paths': paths,
                      'batch_wall_time_ms': (time.time()-t0)*1000}
            path = out/row['template']/(row['item_id']+'.output.json')
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(result, indent=2)+'\n')
    print(f'[done] wrote {len(work)} predictions to {out}')


if __name__ == '__main__':
    main()
