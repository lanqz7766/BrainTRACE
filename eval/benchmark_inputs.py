"""Model-visible inputs for released Parquet and historical question JSONL.

Targets, references, rubrics and backend authoring notes are never prompt fields.
"""
from __future__ import annotations
import json
import re
from pathlib import Path

METADATA_FIELDS = {
    'patient_id_anon', 'n_shown_tps', 'shown_tp_labels',
    'shown_relative_days_from_first_tp', 'age_bucket', 'sex', 'sequence_type',
    'site_hint', 'structure_of_interest', 'structure_name', 'post_contrast_flag',
    'tumor_context_flag', 'voxel_size_mm', 'scanner_model',
}


def load_items(sample_file, metadata_file=None, template=None, image_selection_file=None):
    path = Path(sample_file)
    if path.suffix == '.parquet':
        import pyarrow.parquet as pq
        rows = pq.read_table(path).to_pylist()
    else:
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    sidecar = {}
    if metadata_file:
        for line in Path(metadata_file).read_text().splitlines():
            if line.strip():
                entry = json.loads(line)
                if entry['item_id'] in sidecar:
                    raise ValueError(f"Duplicate metadata: {entry['item_id']}")
                sidecar[entry['item_id']] = entry
    selections = {}
    if image_selection_file:
        selections = {x["item_id"]: x["image_names"] for x in
                      (json.loads(line) for line in Path(image_selection_file).read_text().splitlines() if line.strip())}
    result = []
    chains = 0
    for row in rows:
        if row.get('track') == 'clinical_reasoning_QA' or row.get('chain_steps'):
            chains += 1
            continue
        row = dict(row)
        row['template'] = row.get('template', '').replace('.', '_')
        if template and row['template'] != template.replace('.', '_'):
            continue
        if 'question_path' not in row:
            if not metadata_file:
                raise ValueError('Parquet/flat JSONL requires --metadata-file; see eval/README.md')
            if row['item_id'] not in sidecar:
                raise ValueError(f"Missing metadata for {row['item_id']}")
            entry = sidecar[row['item_id']]
            for key in ('patient_id_anon', 'study_uids', 'question', 'options'):
                if entry.get(key) != row.get(key):
                    raise ValueError(f"Metadata does not match current {key}: {row['item_id']}")
            md = entry['shown_metadata']
            if set(md) - METADATA_FIELDS:
                raise ValueError(f"Unexpected model-visible metadata: {set(md) - METADATA_FIELDS}")
            for key, column in [('n_shown_tps', 'n_shown_tps'),
                                ('shown_tp_labels', 'shown_tp_labels'),
                                ('shown_relative_days_from_first_tp', 'shown_relative_days')]:
                if column in row and md.get(key) != row[column]:
                    raise ValueError(f"Metadata does not match current {column}: {row['item_id']}")
            row['_shown_metadata'] = md
            row['_metadata_provenance'] = entry.get('provenance', 'unspecified')
        if image_selection_file:
            if row["item_id"] not in selections:
                raise ValueError(f"No recorded image selection for {row['item_id']}")
            row["_selected_image_names"] = selections[row["item_id"]]
        result.append(row)
    if chains:
        print(f'[info] excluded {chains} case-reasoning rows; single-turn adapter only')
    return result


def question_for_item(row, root):
    if 'question_path' in row:
        q = json.loads((Path(root) / row['question_path']).read_text())
        q.setdefault('template', row['template'])
        return q
    return {
        'item_id': row['item_id'], 'template': row['template'],
        'model_text_input': {'rendered_question': row['question'],
                             'options': row.get('options'),
                             'shown_metadata': row['_shown_metadata']},
        'model_image_spec': {k: row[k] for k in
                            ('input_modalities', 'input_planes', 'slice_selection_rule')},
        'backend_authoring': {'study_uids': row['study_uids']},
        '_image_relpaths': row['image_relpaths'],
        '_selected_image_names': row.get('_selected_image_names'),
        '_metadata_provenance': row['_metadata_provenance'],
    }


def _natural(path):
    return tuple(int(s) if s.isdigit() else s.lower()
                 for s in re.split(r'(\d+)', path.name))


def released_image_paths(q, images_root, max_images):
    """Resolve the renderer's image_relpaths; order TP, modality, plane, slice.

    Accept either the dataset root or its images/ directory. Cap by the
    historical rounded linspace rule; this does not select new MRI slices.
    """
    if max_images < 1:
        raise ValueError('--max-images must be positive')
    root = Path(images_root)
    paths = []
    for rel in q['_image_relpaths']:
        rel = Path(rel)
        # image_relpaths are relative to the dataset root.
        candidate = root / rel
        if not candidate.exists() and root.name == 'images' and rel.parts[0] == 'images':
            candidate = root.joinpath(*rel.parts[1:])
        if candidate.is_dir():
            paths.extend(candidate.glob('*.png'))
        elif candidate.is_file():
            paths.append(candidate)
        else:
            raise FileNotFoundError(f"{q['item_id']}: missing rendered input {candidate}")
    paths = sorted(set(paths), key=_natural)
    if not paths:
        raise FileNotFoundError(f"{q['item_id']}: no PNGs in image_relpaths")
    if q.get('_selected_image_names'):
        by_name = {p.name: p for p in paths}
        if len(by_name) != len(paths):
            raise ValueError('Ambiguous PNG basenames in recorded image selection')
        names = q['_selected_image_names']
        if len(names) > max_images:
            raise ValueError(f"{q['item_id']}: recorded {len(names)} images exceeds --max-images {max_images}")
        missing = set(names) - set(by_name)
        if missing:
            raise FileNotFoundError(f"{q['item_id']}: recorded PNGs missing: {sorted(missing)}")
        return [by_name[n] for n in names]
    uids = q['backend_authoring']['study_uids']
    spec = q['model_image_spec']
    planes = ['axial', 'sagittal', 'coronal'] if spec['slice_selection_rule'] == 'full_3d_volume' else spec['input_planes']
    def key(p):
        name = p.name.lower()
        tp = next((i for i, uid in enumerate(uids) if uid.lower() in name), None)
        if tp is None:
            m = re.search(r'(?:^|_)tp(\d+)(?:_|\b)', name)
            tp = int(m.group(1)) if m else None
        mod = next((i for i, m in enumerate(spec['input_modalities'])
                    if re.search(r'(?:^|_)' + re.escape(m.lower()) + r'(?:_|-|\.)', name)), None)
        plane = next((i for i, v in enumerate(planes) if v in name), None)
        if tp is None or tp >= len(uids) or mod is None or plane is None:
            raise ValueError(f"Cannot map PNG to expected TP/modality/plane: {p}")
        return (tp, mod, plane, _natural(p))
    paths.sort(key=key)
    if len(paths) > max_images:
        import numpy as np
        paths = [paths[i] for i in np.linspace(0, len(paths)-1, max_images).round().astype(int)]
    return paths


def load_released_images(q, images_root, max_images):
    from PIL import Image
    paths = released_image_paths(q, images_root, max_images)
    images = []
    for path in paths:
        with Image.open(path) as im:
            images.append(im.convert('RGB'))
    return images, [str(p) for p in paths]


def write_input_manifest(path, work, system, build_text):
    with Path(path).open('w') as f:
        for row, q, images, paths in work:
            f.write(json.dumps({'item_id': row['item_id'], 'template': row['template'],
                'system': system, 'user_text': build_text(q), 'image_paths': paths,
                'n_images': len(images), 'content_order': 'images_then_text',
                'metadata_provenance': q.get('_metadata_provenance', 'historical_question_json')}) + '\n')
