"""Paired validation of pretrained and decoder-fine-tuned multilingual Whisper Small."""
import argparse
import sys
from pathlib import Path

import torch
import transformers
from torch.utils.data import DataLoader
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from src.data.acquire import fetch_file
from src.data.common import ROOT, digest, read_json, read_jsonl, write_json
from src.data.extract import extract_speech
from src.data.text_corrections import apply
from src.evaluation.generated import evaluate, word_errors
from src.training.data import SpeechCollator, SpeechDataset, records

MODEL = "openai/whisper-small"
REVISION = "973afd24965f72e36ca33b3055d56a652f456b4d"
SEED = 20261025


def prepare_speech():
    source = read_json(ROOT / "configs/data_sources.json")
    paths = {f"data/raw/fleurs/{split}.{ext}" for split in ("train", "dev")
             for ext in ("tar.gz", "tsv")}
    specs = [spec for spec in source["files"] if spec["path"] in paths]
    if {spec["path"] for spec in specs} != paths:
        raise ValueError("Missing official FLEURS train/validation specs")
    for spec in specs:
        fetch_file(spec)
    extract_speech({"fleurs": {"split_mapping": {"train": "train", "validation": "dev"}}})


def measure(model, dataset, collator, folder, label):
    predictions = folder / f"{label}_predictions.jsonl"
    cfg = dict(resolved_device="cuda", resolved_precision="fp32",
               generation_max_new_tokens=444, run_id=folder.name)
    summary = evaluate(model, dataset, collator, cfg, predictions, label, "clean_validation")
    errors = characters = 0
    for row in read_jsonl(predictions):
        ref = "".join(row["normalized_reference"].split())
        hyp = "".join(row["normalized_prediction"].split())
        errors += word_errors(" ".join(ref), " ".join(hyp))["errors"]
        characters += len(ref)
    summary.update(cer=errors / characters, character_errors=errors,
                   reference_characters=characters, cer_excludes_whitespace=True)
    write_json(folder / f"{label}_metrics.json", summary)
    print(label, {k: summary[k] for k in ("examples", "wer", "cer")}, flush=True)
    return summary


def train(output, smoke=False):
    if not torch.cuda.is_available():
        raise RuntimeError("Aktifkan GPU di Kaggle atau Colab sebelum training.")
    output.mkdir(parents=True, exist_ok=False)
    transformers.set_seed(SEED)
    prepare_speech()
    proc = WhisperProcessor.from_pretrained(MODEL, revision=REVISION, language="Indonesian",
                                            task="transcribe")
    proc.tokenizer.set_prefix_tokens(language="Indonesian", task="transcribe", predict_timestamps=False)
    train_rows = apply(records("train"), proc)
    val_rows = apply(records("validation"), proc)
    if (len(train_rows), len(val_rows)) != (2538, 345):
        raise ValueError("Unexpected eligible split sizes")
    if {r["recording_id"] for r in train_rows} & {r["recording_id"] for r in val_rows}:
        raise ValueError("Train/validation recording overlap")
    if smoke:
        train_rows, val_rows = train_rows[:8], val_rows[:2]
    training = SpeechDataset(train_rows, proc, "clean")
    validation = SpeechDataset(val_rows, proc, "clean")
    model = WhisperForConditionalGeneration.from_pretrained(
        MODEL, revision=REVISION, use_safetensors=True, attn_implementation="sdpa").to("cuda")
    if model.config.d_model != 768 or model.config.encoder_layers != 12:
        raise ValueError("Unexpected Whisper Small architecture")
    model.generation_config.language = "id"
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None
    model.generation_config.return_timestamps = False
    model.config.use_cache = False
    model.model.encoder.requires_grad_(False)
    collator = SpeechCollator(proc, model.config.decoder_start_token_id)
    loader = DataLoader(training, batch_size=2, shuffle=True, collate_fn=collator,
                        generator=torch.Generator().manual_seed(SEED))
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=5e-6, weight_decay=0.01)
    write_json(output / "run.json", dict(model=MODEL, revision=REVISION, seed=SEED, epochs=1,
               smoke=smoke,
               optimizer="AdamW", lr=5e-6, weight_decay=0.01, batch_size=2, accumulation=4,
               gradient_clip=1.0, frozen="encoder", precision="fp32", torch=torch.__version__,
               transformers=transformers.__version__, python=sys.version, gpu=torch.cuda.get_device_name(),
               train_examples=len(training), validation_examples=len(validation),
               trainer_sha256=digest(Path(__file__)), manifests={
                   name: digest(ROOT / "data/manifests" / name) for name in
                   ("fleurs_train.jsonl", "fleurs_validation.jsonl", "step5_text_corrections.json")}))
    before = measure(model, validation, collator, output, "pretrained")
    model.train()
    model.model.encoder.eval()
    tokens = steps = 0
    for batch_index, batch in enumerate(loader, start=1):
        batch = {k: v.to("cuda") for k, v in batch.items()}
        count = batch["labels"].ne(-100).sum().item()
        loss = model(**batch).loss
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite training loss")
        (loss * count).backward()
        tokens += count
        if batch_index % 4 == 0 or batch_index == len(loader):
            for parameter in model.parameters():
                if parameter.grad is not None:
                    parameter.grad.div_(tokens)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            tokens = 0
            steps += 1
            if steps % 10 == 0:
                print(f"update {steps}, last minibatch loss {loss.item():.4f}", flush=True)
    label = "smoke_update" if smoke else "epoch1"
    checkpoint = output / label
    if not smoke:
        model.save_pretrained(checkpoint)
        proc.save_pretrained(checkpoint)
    after = measure(model, validation, collator, output, label)
    differences = {k: 100 * (after[k] - before[k]) for k in ("wer", "cer")}
    report = dict(smoke=smoke, updates=steps, checkpoint=None if smoke else str(checkpoint), delta_percentage_points=differences,
                  both_lower=all(value < 0 for value in differences.values()))
    write_json(output / "comparison.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true", help="Check one update on 8 train and 2 validation items")
    args = parser.parse_args()
    train(args.output, smoke=args.smoke)
