"""Training Whisper Tiny dengan profil B, E1, atau E2."""
import argparse
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup

from src.data_loader import SpeechCollator, SpeechDataset
from src.evaluate import evaluate
from src.model import load_model, load_processor
from src.utils import ROOT, load_config, write_json


def save_epoch(folder, model, processor, optimizer, scheduler, epoch, best_wer, config):
    with TemporaryDirectory(dir=folder.parent) as temporary:
        pending = Path(temporary) / folder.name
        model.save_pretrained(pending)
        processor.save_pretrained(pending)
        torch.save({
            "epoch": epoch,
            "best_wer": best_wer,
            "config": config,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
        }, pending / "trainer_state.pt")
        pending.replace(folder)


def train(config, profile, device, *, limit=None, resume=None):
    settings = config["training"]
    if torch.device(device).type == "cpu":
        torch.set_num_threads(settings["cpu_threads"])
    parameters = settings["profiles"][profile]
    run_config = {"config": config, "profile": profile, "limit": limit}
    source = resume or ROOT / settings["pretrained_path"]
    model = load_model(source).to(device)
    processor = load_processor(source)
    dataset = SpeechDataset(config, "train", processor, augment=parameters["augment"], limit=limit)
    validation = SpeechDataset(config, "validation", processor, limit=limit)
    collate = SpeechCollator(processor, model.config.decoder_start_token_id)
    loader = DataLoader(
        dataset, batch_size=settings["batch_size"], shuffle=True, collate_fn=collate,
        generator=torch.Generator(),
    )
    accumulation = settings["gradient_accumulation"]
    steps = math.ceil(len(loader) / accumulation) * settings["epochs"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=parameters["learning_rate"], weight_decay=settings["weight_decay"])
    scheduler = get_linear_schedule_with_warmup(optimizer, math.ceil(steps * settings["warmup_ratio"]), steps)
    first_epoch, best_wer = 0, math.inf
    if resume:
        state = torch.load(Path(resume) / "trainer_state.pt", weights_only=True, map_location="cpu")
        if state["config"] != run_config:
            raise ValueError("Konfigurasi resume berbeda dari checkpoint")
        first_epoch, best_wer = state["epoch"], state["best_wer"]
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])

    output = ROOT / "outputs/models" / profile
    output.mkdir(parents=True, exist_ok=True)
    for epoch in range(first_epoch, settings["epochs"]):
        checkpoint = output / f"epoch-{epoch + 1}"
        if checkpoint.exists():
            raise FileExistsError(f"Checkpoint sudah ada: {checkpoint}. Pakai --resume untuk melanjutkan.")
        dataset.epoch = epoch
        loader.generator.manual_seed(settings["seed"] + epoch)
        torch.manual_seed(settings["seed"] + epoch)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for index, batch in enumerate(loader):
            batch = {key: value.to(device) for key, value in batch.items()}
            loss = model(**batch).loss
            if not torch.isfinite(loss):
                raise FloatingPointError("Loss training tidak finite")
            group_size = min(accumulation, len(loader) - (index // accumulation) * accumulation)
            (loss / group_size).backward()
            loss_sum += loss.item()
            if (index + 1) % accumulation == 0 or index + 1 == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), settings["max_grad_norm"], error_if_nonfinite=True)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
        scores = evaluate(model, validation, device)
        is_best = scores["wer"] < best_wer
        best_wer = min(best_wer, scores["wer"])
        save_epoch(checkpoint, model, processor, optimizer, scheduler, epoch + 1, best_wer, run_config)
        result = {"epoch": epoch + 1, "loss": loss_sum / len(loader), **scores}
        write_json(ROOT / "outputs/logs" / profile / f"epoch-{epoch + 1}.json", result)
        if is_best:
            write_json(output / "best.json", {"checkpoint": checkpoint.name, **result})
        print(result, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=ROOT / "config/config.yaml")
    parser.add_argument("--profile", choices=("B", "E1", "E2"), default="B")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit harus positif")
    train(load_config(args.config), args.profile, args.device, limit=args.limit, resume=args.resume)


if __name__ == "__main__":
    main()
