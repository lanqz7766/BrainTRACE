#!/usr/bin/env python3
"""Rescore existing RSP predictions; never runs inference or an LLM judge."""
import argparse
import json
import sys
from pathlib import Path
import pyarrow.parquet as pq
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scoring'))
from score_closed_form import closed_match

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset', required=True, help='test.parquet or dataset root')
    ap.add_argument('--predictions', required=True, help='JSONL with item_id and raw_output')
    ap.add_argument('--output', required=True)
    args=ap.parse_args()
    path=Path(args.dataset)
    if path.is_dir(): path=path/'data/test.parquet'
    rows=[r for r in pq.read_table(path).to_pylist() if r['sub_category']=='Resp']
    predictions={}
    for line in Path(args.predictions).read_text().splitlines():
        if not line.strip(): continue
        rec=json.loads(line)
        if rec['item_id'] in predictions: raise ValueError('Duplicate prediction: '+rec['item_id'])
        predictions[rec['item_id']]=rec['raw_output']
    missing=[r['item_id'] for r in rows if r['item_id'] not in predictions]
    if missing: raise ValueError(f'{len(missing)} RSP predictions missing; refusing partial denominator')
    flags=[dict(item_id=r['item_id'],track=r['track'],
                correct=closed_match(predictions[r['item_id']],r['gt_value'],r['options'])) for r in rows]
    result=dict(n=len(flags),correct=sum(x['correct'] for x in flags))
    result['accuracy_pct']=100*result['correct']/result['n']
    result['per_track']={t:dict(n=sum(x['track']==t for x in flags),
        correct=sum(x['correct'] for x in flags if x['track']==t)) for t in sorted({x['track'] for x in flags})}
    result['records']=flags
    Path(args.output).write_text(json.dumps(result,indent=2)+'\n')
    print({k:v for k,v in result.items() if k!='records'})

if __name__=='__main__': main()
