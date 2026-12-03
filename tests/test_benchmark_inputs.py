import json
import sys
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'eval'))
from benchmark_inputs import load_items, question_for_item, released_image_paths
from vlm_eval_api import build_user_text
from vlm_eval_qwen import build_messages

class InputTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.row = dict(item_id='example', template='L4.5', track='3D',
            patient_id_anon='P', study_uids=['ZFIRST', 'ASECOND'],
            question='Which category?', options=['CR','PD'],
            image_relpaths=['images/3D/L4_5/example/'],
            input_modalities=['t2w'], input_planes=['axial'],
            slice_selection_rule='multi_slice_contiguous_N',
            gt_value='DO_NOT_EXPOSE', rubric_json='PRIVATE_RUBRIC',
            reference_answer='PRIVATE_REFERENCE')
        self.entry = {k:self.row[k] for k in ('item_id','patient_id_anon','study_uids','question','options')}
        self.entry['shown_metadata'] = {'shown_tp_labels':['TP_a','TP_b'], 'tumor_context_flag':'post-treatment tumor study'}
        self.meta = self.root/'meta.jsonl'
        self.meta.write_text(json.dumps(self.entry)+'\n')
        self.sample = self.root/'test.parquet'
        import pyarrow as pa
        import pyarrow.parquet as pq
        pq.write_table(pa.Table.from_pylist([self.row]), self.sample)
    def tearDown(self): self.tmp.cleanup()
    def question(self):
        row = load_items(self.sample, self.meta)[0]
        return question_for_item(row, self.root)
    def test_targets_not_in_prompt(self):
        text = build_user_text(self.question())
        self.assertIn('post-treatment tumor study', text)
        for marker in ['DO_NOT_EXPOSE','PRIVATE_RUBRIC','PRIVATE_REFERENCE']:
            self.assertNotIn(marker, text)
    def test_stale_metadata_fails(self):
        self.entry['study_uids'] = ['WRONG']
        self.meta.write_text(json.dumps(self.entry)+'\n')
        with self.assertRaisesRegex(ValueError, 'study_uids'): load_items(self.sample, self.meta)
    def test_missing_metadata_fails(self):
        with self.assertRaisesRegex(ValueError, 'metadata-file'): load_items(self.sample)
    def test_hidden_metadata_fails(self):
        self.entry['shown_metadata']['gt_value'] = 'DO_NOT_EXPOSE'
        self.meta.write_text(json.dumps(self.entry)+'\n')
        with self.assertRaisesRegex(ValueError, 'Unexpected'): load_items(self.sample, self.meta)
    def test_tp_and_numeric_slice_order_and_cap(self):
        folder = self.root/'images/3D/L4_5/example';folder.mkdir(parents=True)
        for uid in ['ASECOND','ZFIRST']:
            for i in [10,2,0]: (folder/f'{uid}_coreg_t2w-raw-axi_axial_slice_{i}.png').touch()
        paths = released_image_paths(self.question(), self.root, 99)
        self.assertEqual([p.name for p in paths], [f'{u}_coreg_t2w-raw-axi_axial_slice_{i}.png' for u in ['ZFIRST','ASECOND'] for i in [0,2,10]])
        self.assertEqual(released_image_paths(self.question(), self.root/'images', 3), [paths[i] for i in [0,2,5]])
    def test_recorded_selection_order_and_missing_names(self):
        folder=self.root/'images/3D/L4_5/example';folder.mkdir(parents=True)
        for name in ['a.png','b.png']: (folder/name).touch()
        q=self.question();q['_selected_image_names']=['b.png','a.png']
        self.assertEqual([p.name for p in released_image_paths(q,self.root,2)],['b.png','a.png'])
        with self.assertRaisesRegex(ValueError,'exceeds'): released_image_paths(q,self.root,1)
        q['_selected_image_names']=['missing.png']
        with self.assertRaises(FileNotFoundError): released_image_paths(q,self.root,2)

    def test_images_before_text(self):
        messages = build_messages(self.question(), 2)
        self.assertEqual([x['type'] for x in messages[1]['content']], ['image','image','text'])
    def test_legacy_jsonl(self):
        q = self.question()
        (self.root/'question.json').write_text(json.dumps(q))
        sample = self.root/'sample.jsonl'
        sample.write_text(json.dumps({'item_id':'example','template':'L4_5','question_path':'question.json'})+'\n')
        self.assertEqual(build_user_text(question_for_item(load_items(sample)[0],self.root)),build_user_text(q))
    def test_missing_image_fails(self):
        with self.assertRaises(FileNotFoundError): released_image_paths(self.question(),self.root,6)
    def test_chain_rows_excluded(self):
        path=self.root/'chain.jsonl'
        path.write_text(json.dumps({'item_id':'chain','track':'clinical_reasoning_QA','chain_steps':[{}]})+'\n')
        self.assertEqual(load_items(path),[])

if __name__ == '__main__': unittest.main()
