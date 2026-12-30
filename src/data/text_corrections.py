"""Versioned Step 5 punctuation-encoding overlay; immutable source labels remain intact."""
import argparse
import copy
from datetime import datetime, timezone
from pathlib import Path
from .common import ROOT, digest, read_json, read_jsonl, write_json

PATH = ROOT/'data/manifests/step5_text_corrections.json'
POLICY = 'step5-reversible-punctuation-v1'


def replacements():
    result = {}
    for char in '\u2013\u2014\u2018\u2019\u201c\u201d\u2026':
        for codec in ('cp1252', 'latin1'):
            try:
                bad = char.encode('utf-8').decode(codec)
            except UnicodeDecodeError:
                continue
            assert bad.encode(codec).decode('utf-8') == char
            result[bad] = char
    return result


def correct(text):
    for bad, good in replacements().items():
        text = text.replace(bad, good)
    return text


def validate(document):
    if document['policy'] != POLICY or document['no_final_test_access'] is not True:
        raise ValueError('Unknown text correction policy')
    expected = {}
    for split in ('train', 'validation'):
        if digest(ROOT/f'data/manifests/fleurs_{split}.jsonl') != document['manifest_sha256'][split]:
            raise ValueError('Text correction source manifest changed')
        for row in read_jsonl(ROOT/f'data/manifests/fleurs_{split}.jsonl'):
            if row['eligible'] and correct(row['training_target']) != row['training_target']:
                expected[row['recording_id']] = row
    changes = document['corrections']
    if len(changes) != len(expected) or {c['recording_id'] for c in changes} != set(expected):
        raise ValueError('Incomplete or duplicate text corrections')
    for change in changes:
        row = expected[change['recording_id']]
        if (change['split'] != row['split'] or change['original_target'] != row['training_target']
                or change['corrected_target'] != correct(row['training_target'])
                or change['audio_sha256'] != row['audio_sha256']
                or change['original_token_count'] != row['target_token_count']):
            raise ValueError('Correction differs from the reversible punctuation rule/source')
    return document


def build():
    from src.training.model import load_processor
    proc = load_processor()
    changes = []
    for split in ('train', 'validation'):
        for row in read_jsonl(ROOT/f'data/manifests/fleurs_{split}.jsonl'):
            target = correct(row['training_target'])
            if row['eligible'] and target != row['training_target']:
                count = len(proc.tokenizer(target).input_ids)
                if not 4 < count <= 448:
                    raise ValueError('Corrected target violates the token contract')
                changes.append({'recording_id': row['recording_id'], 'split': split,
                    'audio_sha256': row['audio_sha256'], 'original_target': row['training_target'],
                    'corrected_target': target, 'original_token_count': row['target_token_count'],
                    'corrected_token_count': count})
    document = {'policy': POLICY, 'manifest_sha256': {s: digest(ROOT/f'data/manifests/fleurs_{s}.jsonl')
                for s in ('train', 'validation')}, 'corrections': changes, 'no_final_test_access': True,
                'scope': 'Step5 experiment targets/scoring references only; original manifests and all test artifacts unchanged',
                'reason': 'Human review flagged UTF-8 punctuation decoded as Windows-1252; exact reversible byte mapping, no lexical edits'}
    validate(document)
    if PATH.exists() and read_json(PATH) != document:
        raise ValueError('Existing correction overlay changed; review before replacing it')
    write_json(PATH, document)
    print({'correction_manifest': str(PATH), 'counts': {s: sum(c['split'] == s for c in changes) for s in ('train', 'validation')}}, flush=True)
    return document


def apply(rows, processor):
    document = validate(read_json(PATH))
    changes = {c['recording_id']: c for c in document['corrections']}
    result = copy.deepcopy(rows)
    for row in result:
        if row['split'] not in ('train', 'validation'):
            raise ValueError('Final test is inaccessible to the Step5 correction overlay')
        change = changes.get(row['recording_id'])
        if change:
            if row['training_target'] != change['original_target']:
                raise ValueError('Correction already applied or source differs')
            count = len(processor.tokenizer(change['corrected_target']).input_ids)
            if count != change['corrected_token_count']:
                raise ValueError('Corrected tokenizer count changed')
            row['source_training_target'] = row['training_target']
            row['training_target'] = change['corrected_target']
            row['target_token_count'] = count
            row['text_correction_policy'] = POLICY
    return result


def resolve(recording_id, folder=None):
    from .listening import FOLDER
    folder = Path(folder) if folder else FOLDER
    document = validate(read_json(PATH))
    correction = next((c for c in document['corrections'] if c['recording_id'] == recording_id), None)
    reviews = read_json(folder/'reviews.json')
    if not correction or reviews.get(recording_id, {}).get('decision') != 'issue':
        raise ValueError('An actual encoding correction and human issue are required')
    entry = {'recording_id': recording_id, 'kind': POLICY, 'review_sha256': digest(folder/'reviews.json'),
             'correction_sha256': digest(PATH), 'pack_sha256': digest(folder/'pack.json'),
             'utc': datetime.now(timezone.utc).isoformat(),
             'reason': 'Engineering resolution of the explicitly reported punctuation encoding defect; human issue retained unchanged'}
    existing = read_json(folder/'resolutions.json') if (folder/'resolutions.json').exists() else {}
    existing[recording_id] = entry
    write_json(folder/'resolutions.json', existing)
    return entry


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--resolve-recording-id')
    args = parser.parse_args()
    build()
    if args.resolve_recording_id:
        print(resolve(args.resolve_recording_id))
