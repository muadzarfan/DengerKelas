"""Persiapan FLEURS dan batch Whisper. Audio tetap disimpan secara lokal."""
import argparse
import csv
import hashlib
from math import gcd
from pathlib import PurePosixPath, PureWindowsPath
import re
import unicodedata

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf
import torch

from src.model import load_processor
from src.utils import ROOT, load_config, read_jsonl, write_jsonl

SPLITS = {"train": "train", "validation": "dev", "test": "test"}


def training_text(text):
    return ' '.join(unicodedata.normalize('NFC', text).split())


def suspect_mojibake(text):
    return bool(re.search('[\u00c2\u00c3][\u0080-\u00bf]',text))


def metadata_rows(path):
    # FLEURS TSV is not RFC-style quoted CSV. QUOTE_NONE preserves literal
    # quotation marks and avoids joining/truncating rows containing quotes.
    with open(path, encoding='utf-8', newline='') as handle:
        for line, row in enumerate(csv.reader(handle, delimiter='\t', quoting=csv.QUOTE_NONE), 1):
            if len(row) != 7:
                raise ValueError(f'Unexpected TSV schema at {path}:{line}: {len(row)} columns')
            source_id, filename, raw, normalized, graphemes, samples, gender = row
            if (PurePosixPath(filename).name != filename or PureWindowsPath(filename).name != filename
                    or not filename.endswith('.wav')):
                raise ValueError('Unsafe or unexpected source audio filename')
            yield {'source_sentence_id': source_id, 'source_filename': filename,
                   'raw_transcription': raw, 'source_normalized_transcription': normalized,
                   'source_graphemes': graphemes, 'metadata_num_samples': int(samples),
                   'source_gender': gender, 'source_metadata_line': line}


def read_audio(path, target_rate=16000):
    x, sr = sf.read(path, dtype='float32', always_2d=True)
    if not len(x) or not np.isfinite(x).all():
        raise ValueError('Empty or nonfinite audio')
    x = x.mean(axis=1, dtype=np.float32)
    if sr != target_rate:
        factor = gcd(int(sr), int(target_rate))
        x = resample_poly(x, target_rate // factor, sr // factor).astype(np.float32)
    return np.ascontiguousarray(x), target_rate


def stable_seed(recording_id, condition, epoch=0, seed=20261025):
    data = f'{seed}|{recording_id}|{condition}|{epoch}'.encode('utf-8')
    return int.from_bytes(hashlib.sha256(data).digest()[:8], 'big')


def noise_segment(noise, offset, length):
    noise = np.asarray(noise, np.float32)
    if noise.ndim != 1 or not len(noise) or length < 1:
        raise ValueError('Noise and speech must be nonempty mono arrays')
    return noise[(np.arange(length, dtype=np.int64) + int(offset)) % len(noise)].copy()


def mix_at_snr(speech, noise, snr_db, peak_limit=.99):
    speech = np.asarray(speech, np.float32)
    noise = np.asarray(noise, np.float32)
    if speech.ndim != 1 or speech.shape != noise.shape or not len(speech):
        raise ValueError('Speech/noise need the same nonempty mono shape')
    if not np.isfinite(speech).all() or not np.isfinite(noise).all():
        raise ValueError('Nonfinite component')
    ps = float(np.mean(speech.astype(np.float64)**2))
    pn = float(np.mean(noise.astype(np.float64)**2))
    if pn <= 0:
        raise ValueError('Zero-energy noise cannot realize the requested SNR')
    if ps <= 0:
        return speech.copy(), speech.copy(), np.zeros_like(noise), {'applied':False, 'reason':'zero_speech_energy','measured_snr_db':None}
    alpha = np.sqrt(ps/(pn*10**(float(snr_db)/10)))
    clean_component = speech.astype(np.float64)
    noise_component = noise.astype(np.float64) * alpha
    peak = float(np.max(np.abs(clean_component + noise_component)))
    gain = min(1.0, peak_limit/peak) if peak else 1.0
    clean_component *= gain
    noise_component *= gain
    mixture = (clean_component + noise_component).astype(np.float32)
    snr = 10*np.log10(np.mean(clean_component**2)/np.mean(noise_component**2))
    return mixture, clean_component, noise_component, {'applied':True,'requested_snr_db':float(snr_db),
        'measured_snr_db':float(snr),'noise_gain':float(alpha),'common_gain':float(gain),'peak':float(np.max(np.abs(mixture)))}


def manifest_path(config, split):
    return ROOT / config["data"]["processed_root"] / f"fleurs_{split}.jsonl"


def records(config, split):
    rows = [row for row in read_jsonl(manifest_path(config, split)) if row["eligible"]]
    if not rows or any(row["split"] != split for row in rows):
        raise ValueError(f"Manifest kosong atau split tidak cocok: {split}")
    if len({row["recording_id"] for row in rows}) != len(rows):
        raise ValueError(f"Recording ID duplikat: {split}")
    return rows


def prepare(config):
    folder = ROOT / config["data"]["fleurs_root"]
    processor = load_processor(ROOT / config["training"]["pretrained_path"])
    higher_priority = set()
    for split in ("test", "validation", "train"):
        source = SPLITS[split]
        rows = []
        seen = set()
        for item in metadata_rows(folder / f"{source}.tsv"):
            name = item["source_filename"]
            target = training_text(item["raw_transcription"])
            if not target or suspect_mojibake(target):
                continue
            path = folder / "audio" / source / name
            audio, rate = read_audio(path)
            audio_hash = hashlib.sha256(audio.astype("<f4", copy=False).tobytes()).hexdigest()
            tokens = len(processor.tokenizer(target, truncation=False).input_ids)
            if (len(audio) > rate * 30 or np.sqrt(np.mean(audio ** 2)) <= 1e-6
                    or tokens > 448 or audio_hash in higher_priority
                    or (split == "train" and audio_hash in seen)):
                continue
            rows.append({
                "recording_id": f"{source}/{name}",
                "split": split,
                "eligible": True,
                "audio_path": path.relative_to(ROOT).as_posix(),
                "training_target": target,
                "prepared_num_samples": len(audio),
            })
            seen.add(audio_hash)
        if not rows:
            raise ValueError(f"Split tanpa rekaman yang lolos: {split}")
        higher_priority.update(seen)
        write_jsonl(manifest_path(config, split), rows)
        print(f"{split}: {len(rows)} rekaman")


class SpeechDataset(torch.utils.data.Dataset):
    def __init__(self, config, split, processor, *, augment=False, snr=None, limit=None):
        if augment and split != "train":
            raise ValueError("Augmentasi acak hanya untuk train")
        self.rows = records(config, split)[:limit]
        self.processor = processor
        self.noise = read_audio(ROOT / config["data"]["noise"][split])[0] if augment or snr is not None else None
        self.augment, self.snr = augment, snr
        self.seed = config["training"]["seed"]
        self.epoch = 0

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        audio, rate = read_audio(ROOT / row["audio_path"])
        if len(audio) != row["prepared_num_samples"] or len(audio) > rate * 30:
            raise ValueError(f"Durasi di luar batas: {row['recording_id']}")
        if self.noise is not None:
            condition = "E2_training" if self.augment else f"controlled_noise_{self.snr:g}dB"
            rng = np.random.default_rng(stable_seed(row["recording_id"], condition, self.epoch, self.seed))
            if not self.augment or rng.random() < 0.5:
                snr = rng.uniform(5, 20) if self.augment else self.snr
                offset = rng.integers(max(0, len(self.noise) - len(audio)) + 1)
                noise = noise_segment(self.noise, offset, len(audio))
                audio, _, _, _ = mix_at_snr(audio, noise, snr)
        features = self.processor.feature_extractor(audio, sampling_rate=rate, return_attention_mask=True, return_tensors="np")
        labels = self.processor.tokenizer(row["training_target"], truncation=False).input_ids
        if not labels or len(labels) > 448:
            raise ValueError(f"Target di luar batas: {row['recording_id']}")
        return {
            "input_features": features.input_features[0],
            "attention_mask": features.attention_mask[0],
            "labels": labels,
        }


class SpeechCollator:
    def __init__(self, processor, decoder_start_token_id):
        self.proc, self.start = processor, decoder_start_token_id

    def __call__(self, items):
        features = self.proc.feature_extractor.pad(
            [{'input_features':x['input_features']} for x in items], return_tensors='pt')
        labels = self.proc.tokenizer.pad([{'input_ids':x['labels']} for x in items], return_tensors='pt')
        target = labels.input_ids.masked_fill(labels.attention_mask.ne(1), -100)
        if torch.all(target[:,0].eq(self.start)):
            target = target[:,1:]
        else:
            raise ValueError('Expected exactly one decoder start prefix per example')
        if torch.any(target.ne(-100).sum(dim=1) == 0) or target.shape[1] > 448:
            raise ValueError('Empty/oversized labels')
        return {'input_features':features.input_features,
                'attention_mask':torch.from_numpy(np.stack([x['attention_mask'] for x in items])).long(),
                'labels':target}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Buat manifest dari arsip FLEURS lokal")
    parser.add_argument("--config", default=ROOT / "config/config.yaml")
    args = parser.parse_args()
    prepare(load_config(args.config))
