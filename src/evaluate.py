"""Evaluasi prediksi Whisper dengan WER dan CER."""
import argparse

import torch
from torch.utils.data import DataLoader

from src.data_loader import SpeechCollator, SpeechDataset
from src.model import generate, load_model, load_processor
from src.utils import ROOT, load_config, scoring_text, write_json


def edit_distance(reference, hypothesis):
    previous = list(range(len(hypothesis) + 1))
    for i, expected in enumerate(reference, start=1):
        current = [i]
        for j, actual in enumerate(hypothesis, start=1):
            current.append(min(previous[j] + 1, current[-1] + 1, previous[j - 1] + (expected != actual)))
        previous = current
    return previous[-1]


def error_rates(pairs):
    words = chars = word_errors = char_errors = 0
    for reference, prediction in pairs:
        reference, prediction = scoring_text(reference), scoring_text(prediction)
        ref_words, hyp_words = reference.split(), prediction.split()
        ref_chars, hyp_chars = "".join(ref_words), "".join(hyp_words)
        words += len(ref_words)
        chars += len(ref_chars)
        word_errors += edit_distance(ref_words, hyp_words)
        char_errors += edit_distance(ref_chars, hyp_chars)
    if not words or not chars:
        raise ValueError("Evaluasi perlu transkrip referensi")
    return {"wer": word_errors / words, "cer": char_errors / chars}


@torch.inference_mode()
def evaluate(model, dataset, device):
    model.eval()
    collate = SpeechCollator(dataset.processor, model.config.decoder_start_token_id)
    pairs = []
    for record, batch in zip(dataset.rows, DataLoader(dataset, batch_size=1, collate_fn=collate), strict=True):
        batch = {key: value.to(device) for key, value in batch.items()}
        tokens = generate(model, batch, 444)
        prediction = dataset.processor.tokenizer.batch_decode(
            tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False,
        )[0]
        pairs.append((record["training_target"], prediction))
    return {"examples": len(pairs), **error_rates(pairs)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=ROOT / "config/config.yaml")
    parser.add_argument("--checkpoint")
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--snr", type=float)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit harus positif")
    config = load_config(args.config)
    if torch.device(args.device).type == "cpu":
        torch.set_num_threads(config["training"]["cpu_threads"])
    path = args.checkpoint or ROOT / config["training"]["pretrained_path"]
    processor = load_processor(path)
    dataset = SpeechDataset(config, args.split, processor, snr=args.snr, limit=args.limit)
    metrics = evaluate(load_model(path).to(args.device), dataset, args.device)
    result = {"split": args.split, "snr_db": args.snr, **metrics}
    condition = "clean" if args.snr is None else f"{args.snr:g}dB"
    write_json(ROOT / "outputs/logs" / f"{args.split}-{condition}.json", result)
    print(result)


if __name__ == "__main__":
    main()
