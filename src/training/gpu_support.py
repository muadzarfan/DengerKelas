"""Transport the actual human review using decisions/hashes, without private notes."""
from pathlib import Path
from src.data.common import ROOT, read_json, read_jsonl, digest
from src.data.text_corrections import PATH, POLICY, validate
from src.data.listening import select


def prepare_review():
    return require_review()


def review_status():
    return require_review()


def require_review():
    doc=read_json(ROOT/'data/manifests/step5_listening_attestation.json')
    corrections=validate(read_json(PATH))
    if (doc['schema']!=1 or not doc['private_notes_excluded'] or not doc['no_final_test_access']
            or doc['correction_sha256']!=digest(PATH)):
        raise ValueError('Invalid review attestation/correction hash')
    expected=set()
    for split in ('train','validation'):
        path=ROOT/f'data/manifests/fleurs_{split}.jsonl'
        if digest(path)!=doc['manifest_sha256'][split]:
            raise ValueError('Reviewed manifest differs')
        expected.update(r['recording_id'] for r in select(read_jsonl(path),split))
    decisions=doc['decisions']; corrected={c['recording_id'] for c in corrections['corrections']}
    if len(decisions)!=12 or {r['recording_id'] for r in decisions}!=expected:
        raise ValueError('Review requires the exact twelve selected IDs')
    resolved=0
    for row in decisions:
        if not row['human_listened']:
            raise ValueError('Human listening missing')
        if row['decision']=='match':continue
        resolution=row['resolution']
        if (row['decision']!='issue' or row['recording_id'] not in corrected or not resolution
                or resolution['kind']!=POLICY or resolution['review_sha256']!=doc['review_sha256']
                or resolution['pack_sha256']!=doc['pack_sha256'] or resolution['correction_sha256']!=digest(PATH)):
            raise ValueError('Unresolved human review issue')
        resolved+=1
    return {'status':'passed','reviewed':12,'required':12,'issues':0,'reported_issues':resolved,
            'resolved_issues':resolved,'private_notes_excluded':True,'review_sha256':doc['review_sha256'],
            'pack_sha256':doc['pack_sha256'],'no_final_test_access':True}


def require_verification():
    import torch
    from .gpu_verify import source_hashes
    from .checkpoint import identity
    from .config import environment
    result=read_json(ROOT/'results/step5_gpu/gpu_verification.json')
    current=environment()
    if (result['status']!='passed' or not result['full_state_bitwise_equal']
            or result['source_sha256']!=source_hashes() or result['data_identity']!=identity(corrections=True)
            or result['environment']['versions']!=current['versions']
            or result['environment']['torch_cuda_build']!=current['torch_cuda_build']
            or result['environment']['gpus']!=current['gpus'] or not torch.cuda.is_available()
            or result['physical_batch_size']!=4 or result['gradient_accumulation']!=4
            or result['precision']!='fp16'):
        raise ValueError('Actual matching CUDA diagnostic/reload/resume verification is required')
    return result
