from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader
from transformers import AutoFeatureExtractor, AutoTokenizer, get_linear_schedule_with_warmup

from alzheimers_mm.data import MultimodalCollator, SpeechTranscriptDataset, load_manifest
from alzheimers_mm.models import MultimodalAlzheimerModel
from alzheimers_mm.training.evaluate import evaluate
from alzheimers_mm.utils.seed import set_seed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    train_from_config(config)


def train_from_config(config: dict) -> None:
    data_cfg = config["data"]
    model_cfg = config["model"]
    train_cfg = config["training"]

    set_seed(int(train_cfg.get("seed", 42)))
    output_dir = Path(train_cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest = load_manifest(data_cfg["manifest_path"])
    train_rows = manifest[manifest["split"] == "train"]
    valid_rows = manifest[manifest["split"].isin(["valid", "val", "dev"])]
    if valid_rows.empty:
        raise ValueError("manifest needs a valid/val/dev split for evaluation")

    tokenizer = AutoTokenizer.from_pretrained(model_cfg["text_model_name"])
    audio_processor = AutoFeatureExtractor.from_pretrained(model_cfg["audio_model_name"])
    collator = MultimodalCollator(
        tokenizer=tokenizer,
        audio_processor=audio_processor,
        audio_sample_rate=int(data_cfg["audio_sample_rate"]),
        max_text_length=int(data_cfg["max_text_length"]),
    )

    train_ds = SpeechTranscriptDataset(
        train_rows,
        audio_sample_rate=int(data_cfg["audio_sample_rate"]),
        max_audio_seconds=float(data_cfg["max_audio_seconds"]),
    )
    valid_ds = SpeechTranscriptDataset(
        valid_rows,
        audio_sample_rate=int(data_cfg["audio_sample_rate"]),
        max_audio_seconds=float(data_cfg["max_audio_seconds"]),
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=int(train_cfg["batch_size"]),
        shuffle=True,
        collate_fn=collator,
    )
    valid_loader = DataLoader(
        valid_ds,
        batch_size=int(train_cfg["batch_size"]),
        shuffle=False,
        collate_fn=collator,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MultimodalAlzheimerModel(**model_cfg).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg["learning_rate"]),
        weight_decay=float(train_cfg["weight_decay"]),
    )
    steps = max(len(train_loader) * int(train_cfg["epochs"]), 1)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(steps // 10, 1),
        num_training_steps=steps,
    )
    criterion = nn.BCEWithLogitsLoss()

    best_f1 = -1.0
    for epoch in range(1, int(train_cfg["epochs"]) + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            outputs = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                audio_values=batch["audio_values"].to(device),
                audio_attention_mask=_to_device_or_none(batch["audio_attention_mask"], device),
            )
            loss = criterion(outputs["logits"], batch["labels"].to(device))
            if "mmse" in batch and "mmse" in outputs:
                mmse_loss = nn.functional.mse_loss(outputs["mmse"], batch["mmse"].to(device))
                loss = loss + float(train_cfg["mmse_loss_weight"]) * mmse_loss
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            total_loss += float(loss.item())

        metrics = evaluate(model, valid_loader, device)
        metrics["epoch"] = epoch
        metrics["train_loss"] = total_loss / max(len(train_loader), 1)
        (output_dir / "metrics.jsonl").open("a", encoding="utf-8").write(
            json.dumps(metrics) + "\n"
        )
        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            torch.save(model.state_dict(), output_dir / "best_model.pt")


def _to_device_or_none(tensor, device: torch.device):
    return None if tensor is None else tensor.to(device)


if __name__ == "__main__":
    main()
