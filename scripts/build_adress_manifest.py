from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path


LABELS = {
    "cc": "Control",
    "cd": "AD",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="ADReSS-IS2020-data/train")
    parser.add_argument("--output", default="data/processed/adress_train_manifest.csv")
    parser.add_argument("--valid-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data_root = Path(args.data_root)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for group, label in LABELS.items():
        metadata = read_metadata(data_root / f"{group}_meta_data.txt")
        split_by_subject = make_splits(
            sorted(metadata),
            valid_ratio=args.valid_ratio,
            seed=args.seed,
        )
        for subject_id, meta in metadata.items():
            audio_path = data_root / "Full_wave_enhanced_audio" / group / f"{subject_id}.wav"
            transcript_path = data_root / "transcription" / group / f"{subject_id}.cha"
            if not audio_path.exists() or not transcript_path.exists():
                raise FileNotFoundError(f"missing audio/transcript pair for {subject_id}")
            rows.append(
                {
                    "sample_id": subject_id,
                    "subject_id": subject_id,
                    "audio_path": audio_path.as_posix(),
                    "transcript_path": transcript_path.as_posix(),
                    "label": label,
                    "mmse": meta["mmse"],
                    "age": meta["age"],
                    "gender": meta["gender"],
                    "split": split_by_subject[subject_id],
                }
            )

    rows.sort(key=lambda row: row["sample_id"])
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "sample_id",
                "subject_id",
                "audio_path",
                "transcript_path",
                "label",
                "mmse",
                "age",
                "gender",
                "split",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} rows to {output_path.resolve()}")


def read_metadata(path: Path) -> dict[str, dict[str, str]]:
    rows: dict[str, dict[str, str]] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines()[1:]:
        if not raw_line.strip():
            continue
        parts = [part.strip() for part in raw_line.split(";")]
        if len(parts) != 4:
            raise ValueError(f"bad metadata line in {path}: {raw_line}")
        subject_id, age, gender, mmse = parts
        rows[subject_id] = {
            "age": age,
            "gender": gender,
            "mmse": "" if mmse.upper() == "NA" else mmse,
        }
    return rows


def make_splits(
    subject_ids: list[str],
    valid_ratio: float,
    seed: int,
) -> dict[str, str]:
    shuffled = subject_ids[:]
    random.Random(seed).shuffle(shuffled)
    valid_count = max(1, round(len(shuffled) * valid_ratio))
    valid_subjects = set(shuffled[:valid_count])
    return {
        subject_id: "valid" if subject_id in valid_subjects else "train"
        for subject_id in subject_ids
    }


if __name__ == "__main__":
    main()
