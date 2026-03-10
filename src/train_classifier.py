from __future__ import annotations

import argparse
import pickle
from pathlib import Path

from utils import load_embedding_dataset


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train a classifier from sentence embedding files."
    )
    parser.add_argument(
        "--train-file",
        required=True,
        help="Training embeddings file (.npz or .tsv).",
    )
    parser.add_argument(
        "--dev-file",
        help="Optional development embeddings file (.npz or .tsv).",
    )
    parser.add_argument(
        "--output-model",
        required=True,
        help="Path to save the trained classifier pickle.",
    )
    parser.add_argument(
        "--max-iter",
        type=int,
        default=1000,
        help="Maximum LogisticRegression iterations. Default: 1000",
    )
    parser.add_argument(
        "--C",
        type=float,
        default=1.0,
        help="Inverse regularization strength. Default: 1.0",
    )
    parser.add_argument(
        "--solver",
        default="lbfgs",
        choices=["lbfgs", "liblinear", "newton-cg", "newton-cholesky", "sag", "saga"],
        help="LogisticRegression solver. Default: lbfgs",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import accuracy_score, f1_score
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
    except ImportError as exc:
        raise SystemExit(
            "scikit-learn is required. Run `pip install -r requirements.txt` first."
        ) from exc

    train_data = load_embedding_dataset(args.train_file)
    if not train_data.labels or any(label == "" for label in train_data.labels):
        raise SystemExit("Training embeddings file must contain non-empty labels.")

    classifier = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=args.max_iter,
            C=args.C,
            solver=args.solver,
        ),
    )
    classifier.fit(train_data.embeddings, train_data.labels)

    payload = {
        "model": classifier,
        "classes": list(classifier.classes_),
        "embedding_dim": int(train_data.embeddings.shape[1]),
    }

    output_path = Path(args.output_model)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as handle:
        pickle.dump(payload, handle)

    train_pred = classifier.predict(train_data.embeddings)
    print(
        f"train_accuracy={accuracy_score(train_data.labels, train_pred):.4f} "
        f"train_macro_f1={f1_score(train_data.labels, train_pred, average='macro'):.4f}"
    )

    if args.dev_file:
        dev_data = load_embedding_dataset(args.dev_file)
        if any(label == "" for label in dev_data.labels):
            raise SystemExit("Development embeddings file must contain labels.")
        dev_pred = classifier.predict(dev_data.embeddings)
        print(
            f"dev_accuracy={accuracy_score(dev_data.labels, dev_pred):.4f} "
            f"dev_macro_f1={f1_score(dev_data.labels, dev_pred, average='macro'):.4f}"
        )


if __name__ == "__main__":
    main()
