from __future__ import annotations

import torch

from .metrics import classification_metrics


@torch.no_grad()
def evaluate(model, dataloader, device: torch.device) -> dict[str, float]:
    model.eval()
    labels: list[float] = []
    logits: list[float] = []

    for batch in dataloader:
        model_inputs = {
            "input_ids": batch["input_ids"].to(device),
            "attention_mask": batch["attention_mask"].to(device),
            "audio_values": batch["audio_values"].to(device),
            "audio_attention_mask": _to_device_or_none(batch["audio_attention_mask"], device),
        }
        outputs = model(**model_inputs)
        labels.extend(batch["labels"].cpu().tolist())
        logits.extend(outputs["logits"].cpu().tolist())

    return classification_metrics(labels, logits)


def _to_device_or_none(tensor, device: torch.device):
    return None if tensor is None else tensor.to(device)
