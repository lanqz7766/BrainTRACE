"""Exercise the public shell entry point without APIs, weights, or MRI downloads."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

REPO = Path(__file__).resolve().parents[1]


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='braintrace runner ')
        self.root = Path(self.temp.name)
        self.dataset = self.root/'dataset with spaces'
        (self.dataset/'data').mkdir(parents=True)
        rows = []
        metadata = []
        for iid, track, kind in [('bulk_1','broadQA','closed_form'),
                                 ('threed_1','3D','closed_form'),
                                 ('open_1','broadQA','open_ended'),
                                 ('case_1','clinical_reasoning_QA','chain')]:
            row = dict(item_id=iid, track=track, answer_type=kind, template='L4.5',
                       level=4, sub_category='Resp', patient_id_anon='P',
                       study_uids=['ZFIRST'], question='Which category?',
                       options=['CR','PD'], gt_value='CR',
                       shown_tp_labels=['TP0'], n_shown_tps=1, shown_relative_days=[0],
                       input_modalities=['t2w'], input_planes=['axial'],
                       slice_selection_rule='median_axial_per_tp',
                       image_relpaths=[f'images/{track}/L4_5/{iid}/'])
            rows.append(row)
            entry = {k:row[k] for k in ('item_id','patient_id_anon','study_uids','question','options')}
            entry['shown_metadata'] = dict(patient_id_anon='P', n_shown_tps=1,
                                          shown_tp_labels=['TP0'], shown_relative_days_from_first_tp=[0])
            metadata.append(entry)
            folder=self.dataset/row['image_relpaths'][0];folder.mkdir(parents=True)
            Image.new('RGB',(8,8),'gray').save(folder/'ZFIRST_coreg_t2w-raw-axi_axial.png')
        pq.write_table(pa.Table.from_pylist(rows),self.dataset/'data/test.parquet')
        self.metadata=self.root/'metadata.jsonl'
        self.metadata.write_text(''.join(json.dumps(r)+'\n' for r in metadata))
        self.out=self.root/'output base'
        self.env=os.environ.copy()
        self.env['PATH']=str(Path(sys.executable).parent)+os.pathsep+self.env['PATH']
        for k in ('OPENAI_API_KEY','ANTHROPIC_API_KEY','GOOGLE_API_KEY'):
            self.env.pop(k,None)

    def tearDown(self): self.temp.cleanup()

    def run_entry(self, model='gpt-5.4', *flags, repo=REPO):
        return subprocess.run(['bash',str(repo/'reproduction/reproduce.sh'),model,
            '--dataset',str(self.dataset),'--metadata-file',str(self.metadata),
            '--out',str(self.out),*flags],cwd=self.root,env=self.env,
            capture_output=True,text=True)

    def assert_ok(self, result):
        self.assertEqual(result.returncode,0,result.stdout+'\n'+result.stderr)

    def test_api_dry_run_selects_closed_and_never_scores(self):
        result=self.run_entry('gpt-5.4','--dry-run')
        self.assert_ok(result)
        folder=self.out/'gpt-5.4'
        records=[json.loads(x) for x in (folder/'main_outputs/input_manifest.jsonl').read_text().splitlines()]
        self.assertEqual([r['item_id'] for r in records],['bulk_1','threed_1'])
        self.assertFalse((folder/'scores').exists())
        self.assertEqual(pq.read_table(self.dataset/'data/test.parquet').num_rows,4)

    def test_qwen_dry_run_filters_track_and_forwards_flags(self):
        model='Qwen/Qwen3-VL-8B-Instruct'
        result=self.run_entry(model,'--dry-run','--track','3D','--max-images','24',
                              '--max-model-len','32768','--gpu-mem-util','0.88')
        self.assert_ok(result)
        folder=self.out/model/'main_outputs'
        config=json.loads((folder/'run_config.json').read_text())
        self.assertEqual(config['max_images'],24)
        self.assertEqual(config['max_model_len'],32768)
        self.assertEqual(config['gpu_mem_util'],.88)
        self.assertEqual(config['n_prepared'],1)

    def test_all_mode_dry_run_excludes_case(self):
        self.assert_ok(self.run_entry('gpt-5.4','--mode','all','--dry-run'))
        subset=pq.read_table(self.out/'gpt-5.4/selected_dataset/data/test.parquet')
        self.assertEqual(subset.num_rows,3)

    def test_score_only_uses_selected_denominator_without_images(self):
        pred=self.root/'predictions.jsonl'
        pred.write_text(''.join(json.dumps({'item_id':iid,'raw_output':value})+'\n'
                                for iid,value in [('bulk_1','A'),('threed_1','B')]))
        shutil.rmtree(self.dataset/'images')
        self.assert_ok(self.run_entry('external-model','--score-only','--predictions',str(pred),
                                       '--item-prefix','bulk_','--max-items','1'))
        summary=json.loads((self.out/'external-model/scores/summary.json').read_text())
        self.assertEqual(summary['n_items_in_parquet'],1)
        self.assertEqual(summary['closed_form']['per_track_overall']['broadQA']['n'],1)
        self.assertEqual(summary['closed_form']['per_track_overall']['broadQA']['accuracy_pct'],100)
        self.assertIsNone(summary['judge_model'])

    def test_missing_images_fail_dry_run(self):
        shutil.rmtree(self.dataset/'images')
        self.assertNotEqual(self.run_entry('gpt-5.4','--dry-run').returncode,0)

    def test_bad_modes_and_missing_qwen_cap_fail_before_work(self):
        for model,flags in [('gpt-5.4',['--dry-run','--score-only']),
                            ('Qwen/Qwen3-VL-8B-Instruct',['--dry-run']),
                            ('gpt-5.4',['--mode','chain'])]:
            self.assertNotEqual(self.run_entry(model,*flags).returncode,0)
        self.assertFalse(self.out.exists())

    def test_empty_subset_fails(self):
        result=self.run_entry('gpt-5.4','--template','L9.9','--dry-run')
        self.assertNotEqual(result.returncode,0)
        self.assertIn('no single-turn items',result.stderr)

    def test_normal_phase_routing_with_stub_workers(self):
        # Test orchestration and argument forwarding, not actual model/renderer execution.
        repo=self.root/'stub checkout'
        for d in ('reproduction','eval','scoring'): (repo/d).mkdir(parents=True)
        shutil.copy2(REPO/'reproduction/reproduce.sh',repo/'reproduction/reproduce.sh')
        worker="""import json,sys
from pathlib import Path
with (Path(__file__).resolve().parents[1]/'calls.jsonl').open('a') as f:
 f.write(json.dumps({'script':Path(__file__).name,'args':sys.argv[1:]})+'\\n')
if Path(__file__).name.startswith('vlm_eval'):
 out=Path(sys.argv[sys.argv.index('--out-dir')+1]);out.mkdir(parents=True,exist_ok=True)
"""
        for name in ('reproduction/render_images.py','eval/vlm_eval_qwen.py',
                     'eval/vlm_eval_api.py','scoring/score.py'):
            (repo/name).write_text(worker)
        for model in ('gpt-5.4','Qwen/Qwen2.5-VL-7B-Instruct'):
            with self.subTest(model=model):
                result=self.run_entry(model,'--max-images','6','--max-items','1',repo=repo)
                self.assert_ok(result)
                log=repo/'calls.jsonl'
                calls=[json.loads(x) for x in log.read_text().splitlines()];log.unlink()
                self.assertEqual(len(calls),3)
                self.assertEqual(calls[0]['script'],'render_images.py')
                self.assertIn('--only-missing',calls[0]['args'])
                self.assertEqual(calls[1]['script'],'vlm_eval_qwen.py' if model.startswith('Qwen') else 'vlm_eval_api.py')
                self.assertIn(str(self.metadata),calls[1]['args'])
                self.assertEqual(calls[2]['script'],'score.py')
                selected=calls[2]['args'][calls[2]['args'].index('--dataset')+1]
                self.assertIn(selected+'/data/test.parquet',calls[1]['args'])
                self.assertIn(selected,calls[0]['args'])
                self.assertEqual(calls[2]['args'][calls[2]['args'].index('--mode')+1],'closed')

if __name__ == '__main__': unittest.main()
