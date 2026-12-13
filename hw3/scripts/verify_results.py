"""Проверяет артефакты полных запусков по официальному test MASSIVE (ru)."""

import csv
import json
from pathlib import Path

from datasets import load_dataset


def main() -> None:
    test = load_dataset("mteb/amazon_massive_scenario", "ru")["test"]
    labels = {str(row["id"]): row["label"] for row in test}
    thresholds = {"scratch": .70, "frozen": .60, "finetune": .85}
    for name in ("scratch", "frozen", "finetune", "frozen_cls"):
        root = Path("results/nlp") / name
        if name == "frozen_cls" and not root.exists():
            continue
        for filename in ("metrics.json", "predictions.csv", "loss_curve.png", "confusion_matrix.png"):
            if not (root / filename).is_file():
                raise ValueError(f"Missing artifact: {root / filename}")
        metrics = json.loads((root / "metrics.json").read_text(encoding="utf-8"))
        config = metrics["config"]
        expected = {"fast": False, "epochs": 10, "seed": 42, "batch_size": 64, "max_len": 64}
        for key, value in expected.items():
            if config[key] != value:
                raise ValueError(f"{name}: {key}={config[key]!r}, expected {value!r}")
        for key in ("train_loss", "val_loss", "val_acc"):
            if len(metrics[key]) != config["epochs"]:
                raise ValueError(f"{name}: unexpected length of {key}")
        with (root / "predictions.csv").open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames != ["id", "label", "pred"]:
                raise ValueError(f"{name}: invalid CSV header")
            rows = list(reader)
        if len(rows) != len(labels) or {row["id"] for row in rows} != labels.keys():
            raise ValueError(f"{name}: test coverage or unique ids do not match")
        if any(row["label"] != labels[row["id"]] for row in rows):
            raise ValueError(f"{name}: ground-truth labels do not match the dataset")
        valid_labels = set(labels.values())
        if any(row["pred"] not in valid_labels for row in rows):
            raise ValueError(f"{name}: unknown predicted class")
        accuracy = sum(row["label"] == row["pred"] for row in rows) / len(rows)
        if abs(accuracy - metrics["test_acc"]) > 1e-6:
            raise ValueError(f"{name}: CSV accuracy does not match metrics.json")
        if name in thresholds and accuracy < thresholds[name]:
            raise ValueError(f"{name}: accuracy {accuracy} below threshold {thresholds[name]}")
        for filename in ("loss_curve.png", "confusion_matrix.png"):
            if (root / filename).read_bytes()[:8] != b"\x89PNG\r\n\x1a\n":
                raise ValueError(f"{name}: invalid PNG {filename}")
        print(f"PASS {name}: {len(rows)} test ids, accuracy={accuracy:.6f}")


if __name__ == "__main__":
    main()
