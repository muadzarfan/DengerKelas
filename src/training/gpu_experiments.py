"""Step 5 preflight and sequential controlled GPU experiments using the existing trainer."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import traceback

import soundfile as sf

from src.data.common import ROOT, digest, read_json, read_jsonl, write_json
from .gpu_support import prepare_review as prepare_listening, require_review as require_pass, review_status
from .checkpoint import identity
from .config import environment, load, setup, total_steps
from .data import records
from .integrity import verify_pretrained, verify_noise, verify_checkpoint

FOLDER = ROOT/'results/step5_gpu'
CONDITIONS = ('B', 'E1', 'E2')


def now():
    return datetime.now(timezone.utc).isoformat()


def configurations():
    configs = {k: load(ROOT/f'configs/training_gpu_{k}.json') for k in CONDITIONS}
    b = configs['B']
    expected = {'E1': {'run_id', 'learning_rate'}, 'E2': {'run_id', 'augmentation'}}
    for k, allowed in expected.items():
        differences = {key for key in b.keys() | configs[k].keys() if b.get(key) != configs[k].get(key)}
        if differences != allowed:
            raise ValueError(f'Uncontrolled experiment differences for {k}: {differences}')
    for k, cfg in configs.items():
        if (cfg['kind'] != 'experiment' or cfg['epochs'] != 4 or cfg['max_steps'] != 0
                or cfg['physical_batch_size'] != 4 or cfg['gradient_accumulation'] != 4
                or cfg['device'] != 'cuda' or cfg['precision'] != 'fp16'
                or cfg['validation_conditions'] != ['clean', '15dB', '5dB']
                or cfg['selection_metric'] != 'validation_clean_generated_wer'
                or cfg['generation_max_new_tokens'] != 444 or cfg['eval_every_steps'] != 159):
            raise ValueError(f'Unexpected controlled GPU profile: {k}')
    if (b['learning_rate'] != 1e-5 or configs['E1']['learning_rate'] != 5e-6
            or configs['E2']['learning_rate'] != 1e-5 or b['augmentation'] != 'clean'
            or configs['E1']['augmentation'] != 'clean' or configs['E2']['augmentation'] != 'E2'):
        raise ValueError('B/E1/E2 variable definitions changed')
    return configs


def locked_test_hashes():
    lock = read_json(ROOT/'data/manifests/test_lock.json')
    paths = {'speech_manifest_sha256': 'data/manifests/fleurs_test.jsonl',
             'fixed_noise_recipes_sha256': 'data/manifests/test_noisy_recipes.jsonl',
             'preprocessing_config_sha256': 'configs/data_preparation.json'}
    actual = {k: digest(ROOT/p) for k, p in paths.items()}
    if any(actual[k] != lock[k] for k in paths):
        raise ValueError('Final test integrity lock changed')
    return {**actual, 'policy': 'hash checks only; no test WAV/features/generation/listening'}


def source_hashes():
    paths = list((ROOT/'src/training').glob('*.py')) + [ROOT/'src/evaluation/generated.py',
            ROOT/'src/evaluation/experiments.py', ROOT/'src/data/listening.py', ROOT/'app/listening.html']
    paths += list((ROOT/'src/data').glob('*.py'))
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in sorted(set(paths)) if p.is_file()}


def preflight(folder=FOLDER):
    folder = Path(folder)
    configs = configurations()
    runtime = setup(configs['B'].copy())
    verify_pretrained()
    from src.data.text_corrections import PATH as correction_path, validate
    correction_document = validate(read_json(correction_path))
    counts = {}
    for split in ('train', 'validation'):
        group = records(split)
        for row in group:
            path = ROOT/row['audio_path']
            info = sf.info(path)
            if (info.samplerate != 16000 or info.channels != 1 or info.frames != row['prepared_num_samples']
                    or digest(path) != row['audio_sha256']):
                raise ValueError(f'Audio/manifest mismatch: {row["recording_id"]}')
        counts[split] = len(group)
    if counts != {'train': 2538, 'validation': 345}:
        raise ValueError('Dataset counts changed; review the controlled experiment plan')
    roles = read_json(ROOT/'configs/data_sources.json')['demand']['roles']
    noise = {r['split']: r for r in read_jsonl(ROOT/'data/manifests/demand_noise.jsonl')}
    for split in ('train', 'validation'):
        verify_noise(noise[split], split, roles[split])
    prepare_listening()
    disk = shutil.disk_usage(ROOT)
    env = environment()
    if disk.free < 6*1024**3 or env['available_ram_bytes'] < 3*1024**3:
        raise RuntimeError('Need at least 6 GiB free disk and 3 GiB available RAM before starting')
    result = {'utc': now(), 'status': 'passed', 'full_training_started': False,
              'listening': review_status(), 'environment': env, 'disk_free_bytes': disk.free,
              'data_identity': identity(corrections=True), 'eligible_counts': counts, 'test_lock': locked_test_hashes(),
              'text_corrections': {'policy': correction_document['policy'], 'sha256': digest(correction_path),
                                   'counts': {s: sum(c['split']==s for c in correction_document['corrections']) for s in counts}},
              'source_sha256': source_hashes(),
              'configs': configs, 'optimizer_steps_per_condition': total_steps(configs['B'], counts['train']),
              'resolved_device': runtime['resolved_device'], 'resolved_precision': runtime['resolved_precision'],
              'historical_cpu_hours_per_condition_including_evaluation': [3.36, 3.79],
              'estimate_is_historical_not_guaranteed': True,
              'manual_gate': 'All 12 human listening decisions must pass; no automatic label edits/exclusions',
              'selection': 'lowest clean validation generated corpus WER; earliest checkpoint on ties',
              'final_test_inference': False}
    write_json(folder/'preflight.json', result)
    print({'preflight': str(folder/'preflight.json'), 'listening': result['listening'],
           'steps_per_condition': result['optimizer_steps_per_condition'], 'device': runtime['resolved_device']}, flush=True)
    return result


@contextmanager
def suite_lock(folder):
    # OS byte-range/flock locks release on process exit, including a crash.
    folder.mkdir(parents=True, exist_ok=True)
    handle = (folder/'suite.lock').open('a+b')
    if handle.tell() == 0:
        handle.write(b'0'); handle.flush()
    handle.seek(0)
    acquired = False
    try:
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        acquired = True
        yield
    finally:
        if acquired:
            handle.seek(0)
            if os.name == 'nt':
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()


def reusable_checkpoint(entry, condition):
    """Recover only this condition's recorded output; never carry B into E1/E2."""
    config = read_json(Path(entry['output'])/'run_config.json')
    expected = configurations()[condition]
    if not config['run_id'].startswith(expected['run_id']+'_'):
        raise ValueError('Recorded run identity differs from condition')
    folder = ROOT/'checkpoints'/config['run_id']
    candidates = sorted(folder.glob('checkpoint-[0-9]*'), reverse=True)
    for path in candidates:
        if path.name.endswith('.incomplete'):
            continue
        verify_checkpoint(path)  # A corrupt complete checkpoint is an explicit failure.
        if read_json(path/'progress.json')['global_step'] < total_steps(expected, 2538):
            return path
        # Final checkpoint may exist after a reporting interruption; recompute its
        # final evaluation by resuming from an earlier complete checkpoint instead.
    raise ValueError('No resumable complete checkpoint in this condition; inspect failure before restarting')


def run_suite(folder=FOLDER, recover=False):
    folder = Path(folder)
    with suite_lock(folder):
        from .gpu_support import require_verification
        require_verification()
        check = preflight(folder)
        listening = require_pass()
        state_path = folder/'suite.json'
        state = read_json(state_path) if state_path.exists() else {
            'started_utc': now(), 'conditions': {}, 'data_identity': check['data_identity'],
            'source_sha256': check['source_sha256'], 'configs': check['configs'],
            'test_lock': check['test_lock'], 'listening': listening}
        for key in ('data_identity', 'source_sha256', 'configs', 'test_lock'):
            if state[key] != check[key]:
                raise ValueError(f'Suite {key} changed; do not mix incompatible runs')
        state.update(status='running', pid=os.getpid(), host=socket.gethostname(), updated_utc=now())
        write_json(state_path, state)
        try:
            for condition in CONDITIONS:
                previous = state['conditions'].get(condition)
                if previous and previous['status'] == 'completed':
                    summary = read_json(Path(previous['output'])/'summary.json')
                    if summary['status'] != 'completed' or summary['progress']['global_step'] != 636:
                        raise ValueError('Completed condition has inconsistent evidence')
                    continue
                resume = None
                if previous:
                    if not recover:
                        raise ValueError(f'{condition} was interrupted; inspect logs and use --recover')
                    resume = reusable_checkpoint(previous, condition)
                tag = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
                output = folder/f'{condition}_{tag}'
                entry = {'status': 'running', 'output': str(output), 'started_utc': now(),
                         'resume_from': str(resume) if resume else None,
                         'initialization': 'same pinned pretrained' if not resume else 'same-condition full-state recovery',
                         'prior_attempts': (previous.get('prior_attempts', []) + [
                             {k: v for k, v in previous.items() if k != 'prior_attempts'}]) if previous else []}
                state['conditions'][condition] = entry
                state.update(active_condition=condition, updated_utc=now())
                write_json(state_path, state)
                command = [sys.executable, '-u', '-m', 'src.training.run', '--config',
                           str(ROOT/f'configs/training_gpu_{condition}.json'), '--allow-experiment', '--output', str(output)]
                if resume:
                    command.extend(['--resume', str(resume)])
                # A child process per condition releases all model/optimizer memory.
                # Logs are flushed by -u and remain available during long training.
                with (folder/f'{condition}_{tag}.log').open('w', encoding='utf-8') as log:
                    completed = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                if completed.returncode:
                    entry.update(status='failed', exit_code=completed.returncode, ended_utc=now())
                    raise RuntimeError(f'{condition} failed; inspect {folder}/{condition}_{tag}.log')
                summary = read_json(output/'summary.json')
                if summary['diagnostic_only'] or summary['progress']['global_step'] != 636:
                    raise ValueError('Official condition did not complete all 636 optimizer updates')
                entry.update(status='completed', ended_utc=now(), run_id=summary['run_id'],
                             best_checkpoint=summary['progress']['best_checkpoint'],
                             best_validation_wer=summary['progress']['best_validation_wer'],
                             summary_sha256=digest(output/'summary.json'))
                write_json(state_path, state)
                from src.evaluation.experiments import report
                report(folder)
            state.update(status='completed', active_condition=None, ended_utc=now())
        except BaseException as exc:
            state.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed',
                         error=repr(exc), traceback=traceback.format_exc())
            raise
        finally:
            state['updated_utc'] = now()
            write_json(state_path, state)
        from src.evaluation.experiments import report
        return report(folder)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', action='store_true', help='Run all three full conditions after the human review gate')
    parser.add_argument('--recover', action='store_true', help='Recover interrupted condition using its own full checkpoint')
    args = parser.parse_args()
    if args.recover and not args.run:
        parser.error('--recover requires --run')
    if args.run:
        run_suite(recover=args.recover)
    else:
        preflight()
