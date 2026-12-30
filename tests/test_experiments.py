"""Guards for costly runs and genuine human review; fixtures never write real reviews."""
import copy
import re
import tempfile
from types import SimpleNamespace
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from src.data.common import ROOT, digest, read_json, read_jsonl, write_json, write_jsonl
from src.data.listening import prepare, select, review_status, require_pass, create_app
from src.training.experiments import configurations, locked_test_hashes, run_suite, suite_lock
from src.evaluation.experiments import report
from src.data.text_corrections import PATH as CORRECTIONS, POLICY, correct, validate, apply, resolve


class ExperimentChecks(unittest.TestCase):
    def scratch(self):
        folder = ROOT/'results/step5/test_tmp'
        folder.mkdir(parents=True, exist_ok=True)
        return tempfile.TemporaryDirectory(dir=folder)

    def test_listening_selection_is_reproducible_and_never_test(self):
        for split in ('train', 'validation'):
            rows = read_jsonl(ROOT/f'data/manifests/fleurs_{split}.jsonl')
            chosen = select(rows, split)
            self.assertEqual(chosen, select(list(reversed(rows)), split))
            self.assertEqual(len(chosen), 6)
            self.assertEqual(len({r['source_sentence_id'] for r in chosen}), 6)
            self.assertTrue(all(r['eligible'] and r['split'] == split for r in chosen))
            if split == 'train':
                self.assertEqual([r['source_gender'] for r in chosen].count('FEMALE'), 3)
        with self.assertRaisesRegex(ValueError, 'train/validation'):
            select([], 'test')

    def test_empty_and_uncertain_reviews_cannot_pass(self):
        with self.scratch() as directory:
            folder = Path(directory)
            pack = prepare(folder)
            self.assertEqual(review_status(folder)['status'], 'pending')
            with self.assertRaisesRegex(ValueError, 'pending'):
                require_pass(folder)
            # Explicit synthetic evidence, isolated from the real review folder.
            reviews = {r['recording_id']: {'decision': 'match', 'human_listened': True,
                       'pack_sha256': digest(folder/'pack.json')} for r in pack['examples']}
            reviews[pack['examples'][0]['recording_id']]['decision'] = 'unsure'
            write_json(folder/'reviews.json', reviews)
            with self.assertRaisesRegex(ValueError, 'needs_resolution'):
                require_pass(folder)
            reviews[pack['examples'][0]['recording_id']]['decision'] = 'match'
            write_json(folder/'reviews.json', reviews)
            self.assertEqual(require_pass(folder)['status'], 'passed')
            reviews[pack['examples'][0]['recording_id']]['pack_sha256'] = 'stale-pack'
            write_json(folder/'reviews.json', reviews)
            self.assertEqual(review_status(folder)['reviewed'], 11)

    def test_review_api_requires_local_token_listening_and_selected_id(self):
        with self.scratch() as directory:
            folder = Path(directory)
            client = TestClient(create_app(folder))
            html = client.get('/').text
            token = re.search("const token='([^']+)'", html)[1]
            pack = client.get('/api/pack').json()
            row = pack['examples'][0]
            body = {'recording_id': row['recording_id'], 'decision': 'match',
                    'human_listened': True, 'played_seconds': row['duration_seconds'], 'note': 'isolated test fixture'}
            self.assertEqual(client.post('/api/review', json=body).status_code, 403)
            headers = {'X-Local-Token': token}
            self.assertEqual(client.post('/api/review', json={**body, 'played_seconds': 0}, headers=headers).status_code, 400)
            self.assertEqual(client.post('/api/review', json=body, headers={**headers, 'Origin': 'https://unrelated.invalid'}).status_code, 403)
            self.assertEqual(client.get('/audio/fleurs:id_id:test:unselected').status_code, 404)
            saved = client.post('/api/review', json=body, headers=headers)
            self.assertEqual(saved.status_code, 200)
            self.assertEqual(saved.json()['reviewed'], 1)
            self.assertEqual(len(read_json(folder/'history.json')), 1)

    def test_uncontrolled_profiles_rejected(self):
        configs = configurations()
        self.assertEqual(configs['B']['physical_batch_size']*configs['B']['gradient_accumulation'], 16)
        def changed(path):
            from src.training.config import load
            cfg = load(path)
            if Path(path).stem.endswith('E1'):
                cfg['epochs'] = 3
            return cfg
        with patch('src.training.experiments.load', side_effect=changed):
            with self.assertRaisesRegex(ValueError, 'Uncontrolled'):
                configurations()

    def test_pending_listening_never_starts_training(self):
        with self.scratch() as directory:
            with patch('src.training.experiments.preflight', return_value={}), \
                    patch('src.training.experiments.require_pass', side_effect=ValueError('pending human review')), \
                    patch('src.training.experiments.subprocess.run') as launch:
                with self.assertRaisesRegex(ValueError, 'pending human'):
                    run_suite(Path(directory))
                launch.assert_not_called()
                self.assertFalse((Path(directory)/'suite.json').exists())

    def test_suite_lock_prevents_parallel_launches_and_releases(self):
        with self.scratch() as directory:
            folder = Path(directory)
            with suite_lock(folder):
                with self.assertRaises(OSError):
                    with suite_lock(folder):
                        self.fail('Concurrent run was not blocked')
            with suite_lock(folder):
                pass

    def test_test_lock_rejects_manifest_change(self):
        self.assertIn('hash checks only', locked_test_hashes()['policy'])
        with patch('src.training.experiments.digest', return_value='changed'):
            with self.assertRaisesRegex(ValueError, 'Final test integrity'):
                locked_test_hashes()

    def test_no_checkpoint_selection_from_incomplete_suite(self):
        with self.scratch() as directory:
            folder = Path(directory)
            write_json(folder/'suite.json', {'conditions': {'B': {'status': 'running'}}})
            result = report(folder)
            self.assertEqual(result['status'], 'partial')
            self.assertIsNone(result['selected_condition'])
            self.assertFalse(result['final_test_evaluated'])
            self.assertFalse((folder/'learning_curves.png').exists())

    def test_suite_starts_three_independent_conditions_and_stops_on_failure(self):
        check = {'data_identity': {}, 'source_sha256': {}, 'configs': configurations(), 'test_lock': {}}
        for failed in (False, True):
            with self.subTest(failed=failed), self.scratch() as directory:
                folder = Path(directory)
                calls = []
                def child(command, **kwargs):
                    name = Path(command[command.index('--config')+1]).stem.removeprefix('training_cpu_')
                    self.assertNotIn('--resume', command)
                    calls.append(name)
                    if failed and name == 'E1':
                        return SimpleNamespace(returncode=1)
                    output = Path(command[command.index('--output')+1])
                    write_json(output/'summary.json', {'status': 'completed', 'diagnostic_only': False,
                        'progress': {'global_step': 636, 'best_checkpoint': 'synthetic-fixture-only', 'best_validation_wer': .5},
                        'run_id': 'fixture_'+name})
                    return SimpleNamespace(returncode=0)
                with patch('src.training.experiments.preflight', return_value=check), \
                        patch('src.training.experiments.require_pass', return_value={'status': 'synthetic-fixture-only'}), \
                        patch('src.training.experiments.subprocess.run', side_effect=child), \
                        patch('src.evaluation.experiments.report', return_value={}):
                    if failed:
                        with self.assertRaisesRegex(RuntimeError, 'E1 failed'):
                            run_suite(folder)
                    else:
                        run_suite(folder)
                self.assertEqual(calls, ['B', 'E1'] if failed else ['B', 'E1', 'E2'])
                self.assertEqual(read_json(folder/'suite.json')['status'], 'failed' if failed else 'completed')

    def test_report_uses_clean_best_epoch_and_rejects_wrong_selection(self):
        with self.scratch() as directory:
            folder = Path(directory); output = folder/'B_fixture'
            output.mkdir()
            clean = {159: .4, 318: .3, 477: .3, 636: .5}
            events = [{'event': 'optimizer_step', 'global_step': s, 'train_loss': 1.} for s in range(1, 637)]
            for step, wer in clean.items():
                events.append({'event': 'evaluation', 'global_step': step, 'scope': f'validation_clean_step{step}',
                    'wer': wer, 'loss': 1., 'examples': 345, 'split': 'validation',
                    'prediction_file': str(output/f'validation_clean_step{step}_predictions.jsonl')})
                for condition in ('15dB', '5dB'):
                    write_json(output/f'validation_{condition}_step{step}_metrics.json',
                               {'wer': .6, 'examples': 345, 'split': 'validation'})
            write_jsonl(output/'events.jsonl', events)
            summary = {'progress': {'best_validation_wer': .3, 'best_checkpoint': 'synthetic-fixture-only'}}
            write_json(output/'summary.json', summary)
            entry = {'status': 'completed', 'output': str(output), 'summary_sha256': digest(output/'summary.json')}
            write_json(folder/'suite.json', {'conditions': {'B': entry}})
            result = report(folder)
            self.assertEqual(result['conditions']['B']['best_step'], 318)
            self.assertIsNone(result['selected_condition'])
            self.assertTrue((folder/'learning_curves.png').is_file())
            summary['progress']['best_validation_wer'] = .5
            write_json(output/'summary.json', summary)
            entry['summary_sha256'] = digest(output/'summary.json')
            write_json(folder/'suite.json', {'conditions': {'B': entry}})
            with self.assertRaisesRegex(ValueError, 'Checkpoint choice'):
                report(folder)

    def test_punctuation_repair_is_exact_reversible_and_preserves_normal_text(self):
        source = 'Apollo\u00e2\u20ac\u201cSoyuz'
        self.assertEqual(correct(source), 'Apollo\u2013Soyuz')
        self.assertEqual(source.encode('cp1252').decode('utf8'), correct(source))
        for text in ('Apollo\u2013Soyuz', 'Nama asing: Fran\u00e7ois, C\u00e2mara', '123, belajar!'):
            self.assertEqual(correct(text), text)

    def test_correction_overlay_preserves_source_and_recomputes_tokens(self):
        from src.training.model import load_processor
        from src.training.data import records
        from src.training.checkpoint import identity, signature
        from test_audit_regressions import resume_config
        proc = load_processor()
        original = records('train')
        before = copy.deepcopy(original)
        corrected = apply(original, proc)
        self.assertEqual(original, before)
        self.assertEqual(len(original), len(corrected))
        row = next(r for r in corrected if r['recording_id'].endswith(':5379920305544096473'))
        self.assertIn('Apollo\u2013Soyuz', row['training_target'])
        self.assertIn('Apollo\u00e2\u20ac\u201cSoyuz', row['source_training_target'])
        self.assertEqual(row['target_token_count'], len(proc.tokenizer(row['training_target']).input_ids))
        self.assertNotEqual(identity(), identity(corrections=True))
        cfg=resume_config(); changed=copy.deepcopy(cfg); changed['text_corrections_sha256']='different'
        self.assertNotEqual(signature(cfg),signature(changed))

    def test_arbitrary_word_edit_cannot_enter_overlay(self):
        document=read_json(CORRECTIONS)
        document['corrections'][0]['corrected_target'] += ' invented word'
        with self.assertRaisesRegex(ValueError, 'reversible punctuation'):
            validate(document)

    def test_engineering_resolution_retains_human_issue_and_invalidates_on_review_change(self):
        with self.scratch() as directory:
            folder=Path(directory); pack=prepare(folder)
            rid='fleurs:id_id:train:5379920305544096473'
            reviews={r['recording_id']: {'recording_id':r['recording_id'], 'decision':'match',
                     'human_listened':True, 'pack_sha256':digest(folder/'pack.json')} for r in pack['examples']}
            reviews[rid]['decision']='issue'
            write_json(folder/'reviews.json',reviews)
            original_hash=digest(folder/'reviews.json')
            self.assertEqual(review_status(folder)['status'],'needs_resolution')
            resolve(rid,folder)
            self.assertEqual(digest(folder/'reviews.json'),original_hash)
            status=require_pass(folder)
            self.assertEqual((status['status'],status['reported_issues'],status['resolved_issues']),('passed',1,1))
            reviews[rid]['note']='new question needs review'
            write_json(folder/'reviews.json',reviews)
            self.assertEqual(review_status(folder)['status'],'needs_resolution')


if __name__ == '__main__':
    unittest.main(verbosity=2)
