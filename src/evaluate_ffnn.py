from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from train_ffnn import build_model, resolve_device
from utils import extract_label_sequence, load_embedding_dataset


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained PyTorch feed-forward classifier."
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Path to the trained PyTorch checkpoint.",
    )
    parser.add_argument(
        "--input-tsv",
        required=True,
        help="TSV file containing gold labels.",
    )
    parser.add_argument(
        "--input-embeddings",
        required=True,
        help="Sentence embeddings file (.npz or .tsv).",
    )
    parser.add_argument(
        "--label-column",
        default="category",
        help="Label column name in the TSV file. Default: category",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Mini-batch size for evaluation. Default: 32",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda", "mps"],
        help="Torch device. Default: auto",
    )
    parser.add_argument(
        "--output-json",
        help="Optional JSON file for aggregate metrics.",
    )
    parser.add_argument(
        "--output-predictions",
        help="Optional TSV file containing per-example predictions.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()

    try:
        import numpy as np
        import torch
        from sklearn.metrics import (
            accuracy_score,
            classification_report,
            confusion_matrix,
            f1_score,
        )
        from torch.utils.data import DataLoader, TensorDataset
    except ImportError as exc:
        raise SystemExit(
            "torch, numpy, and scikit-learn are required. Run `pip install -r requirements.txt` first."
        ) from exc

    checkpoint = torch.load(args.model, map_location="cpu")
    device = resolve_device(args.device)

    model = build_model(
        input_dim=int(checkpoint["input_dim"]),
        hidden_dims=list(checkpoint["hidden_dims"]),
        num_classes=int(checkpoint["num_classes"]),
        dropout=float(checkpoint["dropout"]),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    labels = extract_label_sequence(args.input_tsv, label_column=args.label_column)
    dataset = load_embedding_dataset(args.input_embeddings)
    if len(labels) != len(dataset.embeddings):
        raise SystemExit(
            f"Row count mismatch between {args.input_tsv} ({len(labels)}) and "
            f"{args.input_embeddings} ({len(dataset.embeddings)})."
        )
    if int(dataset.embeddings.shape[1]) != int(checkpoint["input_dim"]):
        raise SystemExit(
            f"Embedding dimension mismatch: model expects {checkpoint['input_dim']}, "
            f"got {dataset.embeddings.shape[1]}"
        )

    label_to_index = checkpoint["label_to_index"]
    unknown_labels = sorted(set(labels) - set(label_to_index))
    if unknown_labels:
        raise SystemExit(f"Input set contains unseen labels: {unknown_labels}")

    features = np.asarray(dataset.embeddings, dtype=np.float32)
    targets = np.asarray([label_to_index[label] for label in labels], dtype=np.int64)
    data_loader = DataLoader(
        TensorDataset(torch.from_numpy(features), torch.from_numpy(targets)),
        batch_size=args.batch_size,
        shuffle=False,
    )

    predictions: list[int] = []
    with torch.no_grad():
        for batch_inputs, _ in data_loader:
            logits = model(batch_inputs.to(device))
            predictions.extend(logits.argmax(dim=1).cpu().tolist())

    classes = list(checkpoint["classes"])
    predicted_labels = [classes[index] for index in predictions]

    metrics = {
        "num_examples": int(len(predicted_labels)),
        "accuracy": float(accuracy_score(labels, predicted_labels)),
        "macro_f1": float(f1_score(labels, predicted_labels, average="macro")),
        "confusion_matrix_labels": classes,
        "confusion_matrix": confusion_matrix(
            labels,
            predicted_labels,
            labels=classes,
        ).tolist(),
        "report": classification_report(
            labels,
            predicted_labels,
            output_dict=True,
            zero_division=0,
        ),
    }

    print(f"accuracy={metrics['accuracy']:.4f}")
    print(f"macro_f1={metrics['macro_f1']:.4f}")
    print("confusion_matrix_labels=" + "\t".join(classes))
    for label, row in zip(classes, metrics["confusion_matrix"]):
        print(label + "\t" + "\t".join(str(value) for value in row))

    if args.output_json:
        output_json = Path(args.output_json)
        output_json.parent.mkdir(parents=True, exist_ok=True)
        with output_json.open("w", encoding="utf-8") as handle:
            json.dump(metrics, handle, ensure_ascii=False, indent=2)

    if args.output_predictions:
        output_predictions = Path(args.output_predictions)
        output_predictions.parent.mkdir(parents=True, exist_ok=True)
        with output_predictions.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "source_file",
                    "row_number",
                    "id",
                    "gold_label",
                    "predicted_label",
                    "text",
                ],
                delimiter="\t",
            )
            writer.writeheader()
            for index, predicted_label in enumerate(predicted_labels):
                writer.writerow(
                    {
                        "source_file": dataset.source_files[index],
                        "row_number": dataset.row_numbers[index],
                        "id": dataset.ids[index],
                        "gold_label": labels[index],
                        "predicted_label": predicted_label,
                        "text": dataset.texts[index],
                    }
                )


if __name__ == "__main__":
    main()
