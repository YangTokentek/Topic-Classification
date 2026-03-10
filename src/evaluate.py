from __future__ import annotations

import argparse
import csv
import json
import pickle
from pathlib import Path

from utils import load_embedding_dataset


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained classifier on sentence embeddings."
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Path to the trained classifier pickle.",
    )
    parser.add_argument(
        "--input-file",
        required=True,
        help="Embeddings file (.npz or .tsv) to evaluate.",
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
        from sklearn.metrics import accuracy_score, classification_report, f1_score
    except ImportError as exc:
        raise SystemExit(
            "scikit-learn is required. Run `pip install -r requirements.txt` first."
        ) from exc

    with Path(args.model).open("rb") as handle:
        payload = pickle.load(handle)

    classifier = payload["model"]
    data = load_embedding_dataset(args.input_file)
    predictions = classifier.predict(data.embeddings)

    if data.embeddings.shape[1] != payload["embedding_dim"]:
        raise SystemExit(
            f"Embedding dimension mismatch: model expects {payload['embedding_dim']}, "
            f"got {data.embeddings.shape[1]}"
        )

    metrics = {
        "num_examples": int(len(predictions)),
        "has_gold_labels": bool(data.labels and all(label != "" for label in data.labels)),
    }

    if metrics["has_gold_labels"]:
        metrics["accuracy"] = float(accuracy_score(data.labels, predictions))
        metrics["macro_f1"] = float(f1_score(data.labels, predictions, average="macro"))
        metrics["report"] = classification_report(
            data.labels,
            predictions,
            output_dict=True,
            zero_division=0,
        )
        print(f"accuracy={metrics['accuracy']:.4f}")
        print(f"macro_f1={metrics['macro_f1']:.4f}")
    else:
        print("No gold labels found in the input file; predictions only.")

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
            for index, predicted_label in enumerate(predictions):
                writer.writerow(
                    {
                        "source_file": data.source_files[index],
                        "row_number": data.row_numbers[index],
                        "id": data.ids[index],
                        "gold_label": data.labels[index],
                        "predicted_label": predicted_label,
                        "text": data.texts[index],
                    }
                )


if __name__ == "__main__":
    main()
