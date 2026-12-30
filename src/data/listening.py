"""Small human review of train/validation only, independent of model predictions."""
import argparse
import hashlib
import math
import secrets
import threading
from datetime import datetime, timezone
from pathlib import Path

from src.data.common import ROOT, digest, read_json, read_jsonl, write_json

FOLDER = ROOT / 'results/step5/listening'
SEED = 20261025
LOCK = threading.Lock()


def select(rows, split):
    if split not in ('train', 'validation') or any(r['split'] != split for r in rows):
        raise ValueError('Listening review accepts train/validation only')
    eligible = sorted((r for r in rows if r['eligible']), key=lambda r: (r['duration_seconds'], r['recording_id']))
    selected, used = [], set()
    for band in range(3):
        group = eligible[len(eligible)*band//3:len(eligible)*(band+1)//3]
        # Two per duration band; alternate train genders where the source permits.
        for gender in (('FEMALE', 'MALE') if split == 'train' else (None, None)):
            candidates = [r for r in group if r['source_sentence_id'] not in used
                          and (gender is None or r['source_gender'] == gender)]
            if not candidates:
                raise ValueError('Insufficient distinct-content listening examples')
            chosen = min(candidates, key=lambda r: hashlib.sha256(
                f"listening-v1|{SEED}|{r['recording_id']}".encode()).hexdigest())
            selected.append(chosen)
            used.add(chosen['source_sentence_id'])
    return selected


def prepare(folder=FOLDER):
    folder = Path(folder)
    manifests = {s: digest(ROOT/f'data/manifests/fleurs_{s}.jsonl') for s in ('train', 'validation')}
    rows = [r for split in manifests for r in select(read_jsonl(ROOT/f'data/manifests/fleurs_{split}.jsonl'), split)]
    pack = {'schema': 1, 'seed': SEED, 'selection': 'hash choice within three duration bands; train gender balanced',
            'manifest_sha256': manifests, 'examples': rows,
            'no_final_test_access': True, 'scope': 'small semantic spot check, not a whole-corpus guarantee'}
    target = folder/'pack.json'
    if target.exists() and read_json(target) != pack:
        raise ValueError('Listening pack changed; resolve prior reviews before replacing it')
    write_json(target, pack)
    return pack


def review_status(folder=FOLDER):
    folder = Path(folder)
    pack = read_json(folder/'pack.json')
    reviews = read_json(folder/'reviews.json') if (folder/'reviews.json').exists() else {}
    valid = []
    for row in pack['examples']:
        r = reviews.get(row['recording_id'], {})
        if (r.get('pack_sha256') == digest(folder/'pack.json')
                and r.get('decision') in ('match', 'issue', 'unsure')
                and r.get('human_listened') is True):
            valid.append({**r, 'recording_id': row['recording_id']})
    decisions = [r['decision'] for r in valid]
    resolved = set()
    if (folder/'resolutions.json').exists():
        from .text_corrections import PATH, POLICY, validate
        document = validate(read_json(PATH))
        corrected_ids = {c['recording_id'] for c in document['corrections']}
        resolutions = read_json(folder/'resolutions.json')
        for r in valid:
            entry = resolutions.get(r['recording_id'], {})
            if (r['decision'] == 'issue' and r['recording_id'] in corrected_ids and entry.get('kind') == POLICY
                    and entry.get('review_sha256') == digest(folder/'reviews.json')
                    and entry.get('pack_sha256') == digest(folder/'pack.json')
                    and entry.get('correction_sha256') == digest(PATH)):
                resolved.add(r['recording_id'])
    unresolved = sum(r['decision'] != 'match' and r['recording_id'] not in resolved for r in valid)
    return {'status': 'passed' if len(valid) == len(pack['examples']) and not unresolved
            else 'needs_resolution' if unresolved else 'pending',
            'reviewed': len(valid), 'required': len(pack['examples']),
            'issues': unresolved, 'reported_issues': sum(x != 'match' for x in decisions),
            'resolved_issues': len(resolved), 'pack_sha256': digest(folder/'pack.json'),
            'review_sha256': digest(folder/'reviews.json') if (folder/'reviews.json').exists() else None,
            'scope': pack['scope'], 'no_final_test_access': True}


def require_pass(folder=FOLDER):
    folder = Path(folder)
    prepare(folder)  # Reject changed selection/manifests, rather than accepting stale evidence.
    status = review_status(folder)
    if status['status'] != 'passed':
        raise ValueError(f"Human listening review {status['status']}: {status['reviewed']}/{status['required']}; open http://127.0.0.1:7861")
    return status


def create_app(folder=FOLDER):
    from fastapi import FastAPI, HTTPException, Request
    from fastapi.responses import FileResponse, HTMLResponse
    from urllib.parse import urlparse
    folder = Path(folder)
    pack = prepare(folder)
    index = {r['recording_id']: r for r in pack['examples']}
    token = secrets.token_urlsafe(32)
    api = FastAPI(docs_url=None, redoc_url=None)

    @api.get('/', response_class=HTMLResponse)
    def page():
        return (ROOT/'app/listening.html').read_text(encoding='utf-8').replace('__LOCAL_TOKEN__', token)

    @api.get('/api/pack')
    def public_pack():
        reviews = read_json(folder/'reviews.json') if (folder/'reviews.json').exists() else {}
        summary = review_status(folder)
        corrections = {}
        if summary['resolved_issues']:
            from .text_corrections import PATH
            corrections = {c['recording_id']: c['corrected_target'] for c in read_json(PATH)['corrections']}
        return {'examples': [{k: r[k] for k in ('recording_id', 'split', 'duration_seconds', 'training_target', 'source_gender')}
                             for r in pack['examples']], 'reviews': reviews, 'summary': summary,
                'encoding_corrections': corrections}

    @api.get('/api/status')
    def status():
        return review_status(folder)

    @api.get('/audio/{recording_id}')
    def audio(recording_id: str):
        if recording_id not in index:
            raise HTTPException(404, 'Not a selected train/validation example')
        row = index[recording_id]
        path = ROOT/row['audio_path']
        if digest(path) != row['audio_sha256']:
            raise HTTPException(409, 'Audio hash changed')
        return FileResponse(path, media_type='audio/wav')

    @api.post('/api/review')
    async def save_review(request: Request):
        origin = request.headers.get('origin')
        if (request.headers.get('x-local-token') != token
                or (origin and urlparse(origin).netloc != request.headers.get('host'))):
            raise HTTPException(403, 'Use the local review page')
        body = await request.json()
        row = index.get(body.get('recording_id'))
        decision = body.get('decision')
        seconds = body.get('played_seconds')
        if row is None or decision not in ('match', 'issue', 'unsure'):
            raise HTTPException(400, 'Invalid selected example or decision')
        if (type(seconds) not in (float, int) or not math.isfinite(seconds)
                or seconds < row['duration_seconds']*.9 or body.get('human_listened') is not True):
            raise HTTPException(400, 'Listen to the whole clip and confirm before saving')
        note = str(body.get('note', '')).strip()
        if len(note) > 2000 or (decision != 'match' and not note):
            raise HTTPException(400, 'Explain any issue or uncertainty (maximum 2000 characters)')
        entry = {'recording_id': row['recording_id'], 'decision': decision, 'note': note,
                 'played_seconds': seconds, 'human_listened': True, 'pack_sha256': digest(folder/'pack.json'),
                 'utc': datetime.now(timezone.utc).isoformat(), 'source': 'human review in local browser'}
        with LOCK:
            reviews = read_json(folder/'reviews.json') if (folder/'reviews.json').exists() else {}
            previous = reviews.get(row['recording_id'])
            # Retain revisions locally, including previously reported issues.
            history = read_json(folder/'history.json') if (folder/'history.json').exists() else []
            history.append({'previous': previous, 'saved': entry})
            write_json(folder/'history.json', history)
            reviews[row['recording_id']] = entry
            write_json(folder/'reviews.json', reviews)
        return review_status(folder)

    return api


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    if args.prepare_only:
        pack = prepare()
        print({'examples': len(pack['examples']), 'seconds': sum(r['duration_seconds'] for r in pack['examples']),
               **review_status()})
    else:
        import uvicorn
        uvicorn.run(create_app(), host='127.0.0.1', port=7861)
