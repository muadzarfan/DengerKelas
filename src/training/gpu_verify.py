"""Bounded actual CUDA update/generation/reload/full-state resume gate for Step 5."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse
import gc
import subprocess
import sys
import time
from pathlib import Path
import torch
from src.data.common import ROOT,read_json,read_jsonl,write_json,digest
from src.data.text_corrections import apply,PATH
from .config import load,setup,environment
from .checkpoint import identity,state_fingerprint
from .data import records,short_subset,fixed_metric_subset,SpeechDataset
from .engine import Engine
from .model import load_processor

FOLDER=ROOT/'results/step5_gpu'


def source_hashes():
    paths=[p for d in ('src/training','src/data','src/evaluation') for p in (ROOT/d).glob('*.py')]
    return {p.relative_to(ROOT).as_posix():digest(p) for p in sorted(paths)}


def datasets(cfg,processor):
    train_index={r['recording_id']:r for r in records('train')}
    val_index={r['recording_id']:r for r in records('validation')}
    train=apply([train_index[k] for k in cfg['train_recording_ids']],processor)
    validation=apply([val_index[k] for k in cfg['validation_recording_ids']],processor)
    return SpeechDataset(train,processor,'clean',cache_examples=8),SpeechDataset(validation,processor,'clean')


def reference():
    from .gpu_support import require_review
    require_review()
    cfg=load(ROOT/'configs/training_gpu_B.json')
    cfg.update(kind='diagnostic',run_id='diagnostic_colab_gpu_'+time.strftime('%Y%m%d_%H%M%S',time.gmtime()),
               max_steps=2,scheduler='constant',warmup_ratio=0.,text_corrections_sha256=digest(PATH))
    cfg=setup(cfg)
    assert cfg['resolved_device']=='cuda' and cfg['resolved_precision']=='fp16'
    cfg['train_recording_ids']=[r['recording_id'] for r in fixed_metric_subset(records('train'),16,cfg['seed'])]
    cfg['validation_recording_ids']=[r['recording_id'] for r in short_subset(records('validation'),2)]
    proc=load_processor(); train,validation=datasets(cfg,proc)
    engine=Engine(cfg,proc,train,FOLDER/cfg['run_id'])
    engine.inspect_batch([0,1,2,3])
    torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();started=time.perf_counter()
    trained=engine.train_to(2,verify_update=True)
    torch.cuda.synchronize();seconds=time.perf_counter()-started
    metric=engine.evaluate(validation,'gpu_validation_probe')
    checkpoint=engine.save('diagnostic-gpu-step2')
    continuation=engine.train_to(3,verify_update=True)
    torch.cuda.synchronize()
    reference_state=state_fingerprint(engine.model,engine.optimizer,engine.scheduler,engine.progress)
    result={'status':'reference_complete','cfg':cfg,'checkpoint':str(checkpoint),'output':str(engine.output),
            'validation_metric':metric,'fingerprint':reference_state,'scaler':engine.scaler.state_dict(),
            'environment':engine.env,'data_identity':engine.identity,'source_sha256':source_hashes(),
            'two_update_wall_seconds':seconds,'mean_optimizer_update_wall_seconds':seconds/2,
            'optimizer_step_seconds':trained['step_seconds'],'peak_cuda_bytes':torch.cuda.max_memory_allocated(),
            'physical_batch_size':cfg['physical_batch_size'],'gradient_accumulation':cfg['gradient_accumulation'],
            'precision':cfg['resolved_precision'],'no_final_test_access':True}
    path=FOLDER/'gpu_reference.json';write_json(path,result)
    del engine,train,validation,proc;gc.collect();torch.cuda.empty_cache()
    completed=subprocess.run([sys.executable,'-u','-m','src.training.gpu_verify','--resume-check'],cwd=ROOT)
    if completed.returncode:raise RuntimeError('CUDA reload/resume verification failed')
    return read_json(FOLDER/'gpu_verification.json')


def resume_check():
    ref=read_json(FOLDER/'gpu_reference.json');cfg=setup(ref['cfg'].copy())
    cfg['run_id']='diagnostic_colab_gpu_resume_'+time.strftime('%Y%m%d_%H%M%S',time.gmtime())
    cfg['scheduler_total_steps']=2
    proc=load_processor(ref['checkpoint']);train,validation=datasets(cfg,proc)
    engine=Engine(cfg,proc,train,FOLDER/cfg['run_id'],resume=ref['checkpoint'])
    before=engine.progress.copy()
    metric=engine.evaluate(validation,'gpu_reloaded_validation_probe')
    original=read_jsonl(Path(ref['validation_metric']['prediction_file']))
    reloaded=read_jsonl(Path(metric['prediction_file']))
    assert [r['generated_token_ids'] for r in original]==[r['generated_token_ids'] for r in reloaded]
    assert abs(metric['loss']-ref['validation_metric']['loss'])<1e-7
    engine.train_to(3,verify_update=True);torch.cuda.synchronize()
    state=state_fingerprint(engine.model,engine.optimizer,engine.scheduler,engine.progress)
    comparisons={k:state[k]==v for k,v in ref['fingerprint'].items()}
    comparisons['scaler']=engine.scaler.state_dict()==ref['scaler']
    write_json(engine.output/'state_comparison.json',comparisons)
    assert all(comparisons.values()),comparisons
    result={k:v for k,v in ref.items() if k not in ('cfg','fingerprint','scaler','validation_metric')}
    result.update(status='passed',raw_generated_tokens_equal=True,reloaded_loss_equal=True,
                  full_state_bitwise_equal=True,comparisons=comparisons,new_process=True,
                  reference_updates=3,resumed_updates=1,resume_start=before,resume_end=engine.progress.copy())
    write_json(FOLDER/'gpu_verification.json',result)
    print(result,flush=True)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--resume-check',action='store_true')
    args=parser.parse_args()
    resume_check() if args.resume_check else reference()
