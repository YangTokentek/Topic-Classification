from __future__ import annotations

import argparse
import json
from pathlib import Path

from utils import extract_label_sequence, load_embedding_dataset


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train a PyTorch feed-forward classifier on sentence embeddings."
    )
    parser.add_argument(
        "--train-tsv",
        required=True,
        help="Training TSV file containing gold labels.",
    )
    parser.add_argument(
        "--train-embeddings",
        required=True,
        help="Training sentence embeddings file (.npz or .tsv).",
    )
    parser.add_argument(
        "--dev-tsv",
        help="Optional development TSV file containing gold labels.",
    )
    parser.add_argument(
        "--dev-embeddings",
        help="Optional development sentence embeddings file (.npz or .tsv).",
    )
    parser.add_argument(
        "--output-model",
        required=True,
        help="Path to save the trained PyTorch model checkpoint.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=20,
        help="Number of training epochs. Default: 20",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Mini-batch size. Default: 32",
    )
    parser.add_argument(
        "--hidden-dims",
        type=int,
        nargs="+",
        default=[256],
        help="Hidden layer sizes, for example: --hidden-dims 256 128",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-3,
        help="Adam learning rate. Default: 1e-3",
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.2,
        help="Dropout applied after each hidden layer. Default: 0.2",
    )
    parser.add_argument(
        "--label-column",
        default="category",
        help="Label column name in the TSV files. Default: category",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda", "mps"],
        help="Torch device. Default: auto",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed. Default: 42",
    )
    parser.add_argument(
        "--plot-file",
        help="Optional path to save the training curve PNG. Defaults next to the model.",
    )
    return parser


def resolve_device(device_name: str):
    import torch

    if device_name == "cpu":
        return torch.device("cpu")
    if device_name == "cuda":
        return torch.device("cuda")
    if device_name == "mps":
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_model(input_dim: int, hidden_dims: list[int], num_classes: int, dropout: float):
    import torch.nn as nn

    layers: list[nn.Module] = []
    current_dim = input_dim
    for hidden_dim in hidden_dims:
        layers.append(nn.Linear(current_dim, hidden_dim))
        layers.append(nn.ReLU())
        layers.append(nn.Dropout(dropout))
        current_dim = hidden_dim
    layers.append(nn.Linear(current_dim, num_classes))
    return nn.Sequential(*layers)


def make_label_mapping(labels: list[str]) -> tuple[dict[str, int], list[str]]:
    classes = sorted(set(labels))
    label_to_index = {label: index for index, label in enumerate(classes)}
    return label_to_index, classes


def encode_labels(labels: list[str], label_to_index: dict[str, int]) -> list[int]:
    return [label_to_index[label] for label in labels]


def load_split(tsv_path: str, embeddings_path: str, label_column: str):
    labels = extract_label_sequence(tsv_path, label_column=label_column)
    dataset = load_embedding_dataset(embeddings_path)
    if len(labels) != len(dataset.embeddings):
        raise SystemExit(
            f"Row count mismatch between {tsv_path} ({len(labels)}) and "
            f"{embeddings_path} ({len(dataset.embeddings)})."
        )
    return dataset.embeddings, labels


def evaluate_model(model, data_loader, loss_fn, device):
    import torch

    model.eval()
    total_loss = 0.0
    total_examples = 0
    correct = 0

    with torch.no_grad():
        for batch_inputs, batch_labels in data_loader:
            batch_inputs = batch_inputs.to(device)
            batch_labels = batch_labels.to(device)
            logits = model(batch_inputs)
            loss = loss_fn(logits, batch_labels)
            total_loss += loss.item() * batch_inputs.size(0)
            total_examples += batch_inputs.size(0)
            correct += (logits.argmax(dim=1) == batch_labels).sum().item()

    average_loss = total_loss / total_examples if total_examples else 0.0
    accuracy = correct / total_examples if total_examples else 0.0
    return average_loss, accuracy


def save_training_plot(history: list[dict[str, float]], output_path: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit(
            "matplotlib is required to save training curves. Run `pip install -r requirements.txt` first."
        ) from exc

    epochs = [item["epoch"] for item in history]
    train_accuracy = [item["train_accuracy"] for item in history]
    dev_accuracy = [
        item["dev_accuracy"] for item in history if "dev_accuracy" in item
    ]

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_accuracy, marker="o", linewidth=2, label="Train Accuracy")
    if dev_accuracy:
        plt.plot(
            epochs,
            [item.get("dev_accuracy") for item in history],
            marker="s",
            linewidth=2,
            label="Dev Accuracy",
        )
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("FFNN Accuracy by Epoch")
    plt.ylim(0.0, 1.0)
    plt.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
    plt.legend()
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150)
    plt.close()


def main() -> None:
    args = build_parser().parse_args()

    try:
        import numpy as np
        import torch
        from torch.utils.data import DataLoader, TensorDataset
    except ImportError as exc:
        raise SystemExit(
            "torch and numpy are required. Run `pip install -r requirements.txt` first."
        ) from exc

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    train_embeddings, train_labels = load_split(
        args.train_tsv,
        args.train_embeddings,
        args.label_column,
    )

    label_to_index, classes = make_label_mapping(train_labels)
    train_targets = np.asarray(encode_labels(train_labels, label_to_index), dtype=np.int64)
    train_features = np.asarray(train_embeddings, dtype=np.float32)

    device = resolve_device(args.device)
    model = build_model(
        input_dim=int(train_features.shape[1]),
        hidden_dims=args.hidden_dims,
        num_classes=len(classes),
        dropout=args.dropout,
    ).to(device)

    train_dataset = TensorDataset(
        torch.from_numpy(train_features),
        torch.from_numpy(train_targets),
    )
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)

    dev_loader = None
    if args.dev_tsv and args.dev_embeddings:
        dev_embeddings, dev_labels = load_split(
            args.dev_tsv,
            args.dev_embeddings,
            args.label_column,
        )
        unknown_labels = sorted(set(dev_labels) - set(label_to_index))
        if unknown_labels:
            raise SystemExit(f"Development set contains unseen labels: {unknown_labels}")
        dev_targets = np.asarray(encode_labels(dev_labels, label_to_index), dtype=np.int64)
        dev_dataset = TensorDataset(
            torch.from_numpy(np.asarray(dev_embeddings, dtype=np.float32)),
            torch.from_numpy(dev_targets),
        )
        dev_loader = DataLoader(dev_dataset, batch_size=args.batch_size, shuffle=False)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    loss_fn = torch.nn.CrossEntropyLoss()

    best_state = None
    best_metric = float("-inf")
    history: list[dict[str, float]] = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        total_examples = 0
        correct = 0

        for batch_inputs, batch_labels in train_loader:
            batch_inputs = batch_inputs.to(device)
            batch_labels = batch_labels.to(device)

            optimizer.zero_grad()
            logits = model(batch_inputs)
            loss = loss_fn(logits, batch_labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * batch_inputs.size(0)
            total_examples += batch_inputs.size(0)
            correct += (logits.argmax(dim=1) == batch_labels).sum().item()

        train_loss = total_loss / total_examples if total_examples else 0.0
        train_accuracy = correct / total_examples if total_examples else 0.0
        metrics = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
        }

        if dev_loader is not None:
            dev_loss, dev_accuracy = evaluate_model(model, dev_loader, loss_fn, device)
            metrics["dev_loss"] = dev_loss
            metrics["dev_accuracy"] = dev_accuracy
            score = dev_accuracy
        else:
            score = train_accuracy

        if score > best_metric:
            best_metric = score
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

        history.append(metrics)

        summary = (
            f"epoch={epoch} train_loss={train_loss:.4f} "
            f"train_accuracy={train_accuracy:.4f}"
        )
        if dev_loader is not None:
            summary += (
                f" dev_loss={metrics['dev_loss']:.4f} "
                f"dev_accuracy={metrics['dev_accuracy']:.4f}"
            )
        print(summary)

    if best_state is None:
        best_state = {
            key: value.detach().cpu().clone()
            for key, value in model.state_dict().items()
        }

    output_path = Path(args.output_model)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model_state_dict": best_state,
        "input_dim": int(train_features.shape[1]),
        "hidden_dims": args.hidden_dims,
        "num_classes": len(classes),
        "classes": classes,
        "label_to_index": label_to_index,
        "dropout": args.dropout,
        "history": history,
        "label_column": args.label_column,
    }
    torch.save(checkpoint, output_path)

    history_path = output_path.with_suffix(output_path.suffix + ".history.json")
    with history_path.open("w", encoding="utf-8") as handle:
        json.dump(history, handle, ensure_ascii=False, indent=2)

    plot_path = (
        Path(args.plot_file)
        if args.plot_file
        else output_path.with_suffix(output_path.suffix + ".accuracy.png")
    )
    save_training_plot(history, plot_path)
    print(f"plot_file={plot_path}")


if __name__ == "__main__":
    main()
