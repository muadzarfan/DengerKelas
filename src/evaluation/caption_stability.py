"""Compare both caption policies on one timed decoder stream per waveform."""
import argparse
from dataclasses import replace
from difflib import SequenceMatcher
from functools import cached_property
from pathlib import Path
import random
import time

import numpy as np

from src.data.augmentation import mix_at_snr, noise_segment
from src.data.common import ROOT, digest, read_jsonl, write_json
from src.data.preprocessing import read_audio, scoring_text
from src.evaluation.generated import word_errors
from src.evaluation.measurements import distribution
from src.streaming.config import load_settings
from src.streaming.runtime import LocalWhisper
from src.streaming.session import Session
from src.streaming.transcript import AgreementTranscript, Transcript


class CaptionTrace:
    def __init__(self, transcript):
        self.transcript = transcript
        self.frames = []
        self.locked_times = []

    def observe(self, later):
        history = self.transcript.history
        active = self.transcript.active
        self.frames.append((later, tuple(history) + tuple(active)))
        self.locked_times.extend([later] * (len(history) - len(self.locked_times)))

    @cached_property
    def visible_text(self):
        return [self.transcript.text(words).split() for _, words in self.frames]

    def stats(self, reference):
        revisions = 0
        revised_updates = 0
        for previous, latest in zip(self.visible_text, self.visible_text[1:]):
            edits = sum(hi - lo for tag, lo, hi, _, _ in
                        SequenceMatcher(None, previous, latest, autojunk=False).get_opcodes()
                        if tag in ("delete", "replace"))
            revisions += edits
            revised_updates += bool(edits)
        norm_reference = scoring_text(reference)
        prediction = scoring_text(self.transcript.snapshot()["history"])
        word = word_errors(norm_reference, prediction)
        reference_chars = " ".join("".join(norm_reference.split()))
        prediction_chars = " ".join("".join(prediction.split()))
        char = word_errors(reference_chars, prediction_chars)
        first_text = next((t for (t, _), text in zip(self.frames, self.visible_text) if text), None)
        return {"word_revisions": revisions, "updates_with_revisions": revised_updates,
                "first_text_s": first_text, "word_errors": word["errors"],
                "reference_words": word["reference_words"], "character_errors": char["errors"],
                "reference_characters": char["reference_words"]}

    def provisional_to_locked(self):
        delays = []
        for word, locked in zip(self.transcript.history, self.locked_times, strict=True):
            first = next(t for t, words in self.frames
                         if any(AgreementTranscript.agrees(old, word) for old in words))
            delays.append(locked - first)
        return delays


class PairedCaptions:
    def __init__(self, start):
        self.start = start
        self.baseline = CaptionTrace(Transcript())
        self.stable = CaptionTrace(AgreementTranscript())

    def update(self, words, window_start):
        self.baseline.transcript.update(words, window_start)
        self.stable.transcript.update(words, window_start)

    def advance(self, boundary):
        self.baseline.transcript.advance(boundary)
        self.stable.transcript.advance(boundary)

    def finish(self):
        self.baseline.transcript.finish()
        self.stable.transcript.finish()
        self.snapshot()

    def snapshot(self):
        now = time.perf_counter() - self.start
        self.baseline.observe(now)
        self.stable.observe(now)
        return self.baseline.transcript.snapshot()

    def paired_lock_delays(self):
        baseline, stable = self.baseline.transcript.history, self.stable.transcript.history
        match = SequenceMatcher(None, [w.text.strip() for w in baseline],
                               [w.text.strip() for w in stable], autojunk=False)
        matched = []
        for b_start, s_start, length in match.get_matching_blocks():
            for b, s in zip(range(b_start, b_start + length), range(s_start, s_start + length)):
                if abs(baseline[b].midpoint - stable[s].midpoint) <= .5:
                    matched.append(self.stable.locked_times[s] - self.baseline.locked_times[b])
        return matched


def run_stream(backend, settings, audio, reference, source, log_dir):
    rate = settings.sample_rate
    session = Session(backend, settings, rate, log_dir=log_dir, source=source)
    with session.condition:
        pair = PairedCaptions(session.started)
        session.transcript = pair
    try:
        start = time.perf_counter()
        for offset in range(0, len(audio), rate // 4):
            chunk = audio[offset:offset + rate // 4]
            time.sleep(max(0, start + (offset + len(chunk)) / rate - time.perf_counter()))
            session.push(chunk)
    finally:
        session.close()
    if session.error or session.cancelled or session.decoded != len(audio):
        raise RuntimeError(f"Incomplete replay {source}: {session.error}")
    backlog = [e["lag"] for e in session.events if e["event"] == "inference_finish"]
    return {"duration_s": len(audio) / rate, "baseline": pair.baseline.stats(reference),
            "stabilized": pair.stable.stats(reference),
            "settle_delta_s": pair.paired_lock_delays(),
            "baseline_provisional_s": pair.baseline.provisional_to_locked(),
            "stabilized_provisional_s": pair.stable.provisional_to_locked(),
            "shared_backlog_s": backlog,
            "rollovers": sum(e["event"] == "buffer_rollover" for e in session.events)}


def summarize(replays):
    result = {}
    for policy in ("baseline", "stabilized"):
        scores = [replay[policy] for replay in replays]
        totals = {key: sum(s[key] for s in scores) for key in
                  ("word_revisions", "updates_with_revisions", "word_errors", "reference_words",
                   "character_errors", "reference_characters")}
        result[policy] = {**totals, "wer": totals["word_errors"] / totals["reference_words"],
                          "cer": totals["character_errors"] / totals["reference_characters"],
                          "first_text_s": distribution([s["first_text_s"] for s in scores
                                                        if s["first_text_s"] is not None]),
                          "provisional_to_locked_s": distribution(
                              [t for replay in replays for t in replay[f"{policy}_provisional_s"]])}
    for key in ("settle_delta_s", "shared_backlog_s"):
        result[key] = distribution([t for replay in replays for t in replay[key]])
    for key in ("duration_s", "rollovers"):
        result[key] = sum(replay[key] for replay in replays)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Local CTranslate2 model directory")
    args = parser.parse_args()
    settings = replace(load_settings(), model_path=args.model, stabilize_captions=False)
    rate = settings.sample_rate
    eligible = [r for r in read_jsonl(ROOT / "data/manifests/fleurs_validation.jsonl")
                if r["eligible"] and 7.5 * rate <= r["prepared_num_samples"] <= 10 * rate]
    rows = random.Random(477).sample(sorted(eligible, key=lambda r: r["recording_id"]), 9)
    noise = next(r for r in read_jsonl(ROOT / "data/manifests/demand_noise.jsonl")
                 if r["split"] == "validation" and r["environment"] == "OHALLWAY" and r["channel"] == 1)
    noise_path = ROOT / noise["audio_path"]
    if digest(noise_path) != noise["audio_sha256"]:
        raise ValueError("Validation noise checksum mismatch")
    noise_audio, _ = read_audio(noise_path)
    output = ROOT / "results/caption-stability"
    output.mkdir(parents=True, exist_ok=True)
    backend = LocalWhisper(settings)
    model_sha256 = digest(Path(settings.local_model_path) / "model.bin")
    replays = {"clean": [], "noise_5db": []}
    for group, index in enumerate(range(0, len(rows), 3), start=1):
        records = rows[index:index + 3]
        waves = []
        for record in records:
            path = ROOT / record["audio_path"]
            if record["split"] != "validation" or digest(path) != record["audio_sha256"]:
                raise ValueError(f"Validation input checksum mismatch: {record['recording_id']}")
            audio, _ = read_audio(path)
            waves.append(audio)
        gap = np.zeros(rate // 2, dtype=np.float32)
        clean = np.concatenate([waves[0], gap, waves[1], gap, waves[2]])
        segment = noise_segment(noise_audio, group * 16 * rate, len(clean))
        mixed, _, _, mix = mix_at_snr(clean, segment, 5)
        if not mix["applied"] or abs(mix["measured_snr_db"] - 5) > 1e-5:
            raise ValueError("Measured noise ratio differs from 5 dB")
        reference = " ".join(r["training_target"] for r in records)
        for condition, audio in (("clean", clean), ("noise_5db", mixed)):
            source = f"validation_{group}_{condition}"
            print(f"Replaying {source} ({len(audio) / rate:.2f} s)", flush=True)
            replay = run_stream(backend, settings, audio, reference, source, output)
            replay["recordings"] = [r["recording_id"] for r in records]
            replays[condition].append(replay)
            print(f"{source}: {replay['baseline']['word_revisions']} -> "
                  f"{replay['stabilized']['word_revisions']} revisions", flush=True)
    report = {"runtime": backend.metadata(), "settings": settings.to_dict(),
              "model_sha256": model_sha256, "source": "FLEURS Indonesian validation",
              "noise": "DEMAND OHALLWAY ch01 at 5 dB", "seed": 477,
              "negative_settle_delta_means_earlier": True,
              "conditions": {key: summarize(value) for key, value in replays.items()},
              "overall": summarize([replay for values in replays.values() for replay in values]),
              "streams": replays}
    write_json(output / "summary.json", report)
    print(f"Saved {output / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
