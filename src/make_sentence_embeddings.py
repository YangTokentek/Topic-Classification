from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from utils import read_tsv_records, require_column, tokenize_text


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert one or more TSV files into sentence embeddings."
    )
    parser.add_argument("input_files", nargs="+", help="Input TSV files.")
    parser.add_argument(
        "--model",
        required=True,
        help="Path to a trained embedding model (.bin or .npz).",
    )
    parser.add_argument(
        "--output-file",
        required=True,
        help="Output file path. Supports .npz or .tsv.",
    )
    parser.add_argument(
        "--text-column",
        default="text",
        help="Column containing the sentence text. Default: text",
    )
    parser.add_argument(
        "--label-column",
        default="category",
        help="Optional label column to carry into metadata. Default: category",
    )
    parser.add_argument(
        "--id-column",
        default="index_id",
        help="Optional id column to carry into metadata. Default: index_id",
    )
    parser.add_argument(
        "--tokenizer",
        choices=["zh_char", "whitespace"],
        default="zh_char",
        help="Tokenization strategy. Default: zh_char",
    )
    parser.add_argument(
        "--include-text",
        action="store_true",
        help="Include original text in TSV output metadata.",
    )
    parser.add_argument(
        "--pooling",
        choices=["avg", "sif"],
        default="avg",
        help="Sentence embedding pooling method. Default: avg",
    )
    parser.add_argument(
        "--sif-a",
        type=float,
        default=1e-3,
        help="SIF smoothing parameter a. Default: 1e-3",
    )
    parser.add_argument(
        "--sif-remove-pc",
        action="store_true",
        help="For SIF, remove the first principal component after weighted averaging.",
    )
    return parser


def average_sentence_embedding(model, tokens, np):
    dim = model["dim"]
    if not tokens:
        return np.zeros(dim, dtype=np.float32)
    vectors = np.asarray([model["vector_fn"](token) for token in tokens], dtype=np.float32)
    return vectors.mean(axis=0)


def sif_sentence_embedding(model, tokens, token_probabilities, sif_a: float, np):
    dim = model["dim"]
    if not tokens:
        return np.zeros(dim, dtype=np.float32)

    weighted_vectors = []
    for token in tokens:
        probability = token_probabilities.get(token, 0.0)
        weight = sif_a / (sif_a + probability)
        weighted_vectors.append(weight * model["vector_fn"](token))
    return np.asarray(weighted_vectors, dtype=np.float32).mean(axis=0)


def remove_first_principal_component(embeddings, np):
    if len(embeddings) < 2:
        return embeddings
    centered = np.nan_to_num(
        embeddings - embeddings.mean(axis=0, keepdims=True),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    principal_component = vh[0]
    projection = centered @ principal_component
    adjusted = centered - np.outer(projection, principal_component)
    return np.nan_to_num(adjusted, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def compute_token_probabilities(tokenized_sentences):
    token_counts = Counter(token for sentence in tokenized_sentences for token in sentence)
    total_tokens = sum(token_counts.values())
    if total_tokens == 0:
        return {}
    return {
        token: count / total_tokens
        for token, count in token_counts.items()
    }


def load_embedding_model(model_path: str):
    path = Path(model_path)
    if path.suffix == ".npz":
        try:
            import numpy as np
        except ImportError as exc:
            raise SystemExit(
                "numpy is required. Run `pip install -r requirements.txt` first."
            ) from exc

        data = np.load(path, allow_pickle=True)
        backend = str(data["backend"])
        if backend != "svd":
            raise SystemExit(f"Unsupported NPZ embedding backend: {backend}")
        tokens = data["tokens"].tolist()
        vectors = np.asarray(data["vectors"], dtype=np.float32)
        vector_map = {token: vectors[index] for index, token in enumerate(tokens)}
        dim = int(vectors.shape[1])
        zero = np.zeros(dim, dtype=np.float32)
        return {
            "dim": dim,
            "vector_fn": lambda token: vector_map.get(token, zero),
        }

    try:
        import fasttext
    except ImportError as exc:
        raise SystemExit(
            "fasttext is required to load .bin models. Run `pip install -r requirements.txt` first."
        ) from exc

    model = fasttext.load_model(model_path)
    return {
        "dim": model.get_dimension(),
        "vector_fn": model.get_word_vector,
    }


def write_npz(
    output_path: Path,
    records,
    embeddings: np.ndarray,
    id_column: str,
    label_column: str,
    text_column: str,
    np,
) -> None:
    metadata = [
        {
            "source_file": record.source_file,
            "row_number": record.row_number,
            "id": record.values.get(id_column, ""),
            "label": record.values.get(label_column, ""),
            "text": record.values.get(text_column, ""),
        }
        for record in records
    ]
    np.savez_compressed(output_path, embeddings=embeddings, metadata=np.array(metadata, dtype=object))


def write_tsv(
    output_path: Path,
    records,
    embeddings: np.ndarray,
    id_column: str,
    label_column: str,
    text_column: str,
    include_text: bool,
) -> None:
    fieldnames = ["source_file", "row_number", "id", "label", "embedding"]
    if include_text:
        fieldnames.append("text")

    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for record, embedding in zip(records, embeddings):
            row = {
                "source_file": record.source_file,
                "row_number": record.row_number,
                "id": record.values.get(id_column, ""),
                "label": record.values.get(label_column, ""),
                "embedding": json.dumps(embedding.tolist(), ensure_ascii=False),
            }
            if include_text:
                row["text"] = record.values.get(text_column, "")
            writer.writerow(row)


def main() -> None:
    args = build_parser().parse_args()
    try:
        import numpy as np
    except ImportError as exc:
        raise SystemExit(
            "numpy is required. Run `pip install -r requirements.txt` first."
        ) from exc

    records = read_tsv_records(args.input_files)
    require_column(records, args.text_column)

    model = load_embedding_model(args.model)
    tokenized_sentences = [
        tokenize_text(record.values[args.text_column], strategy=args.tokenizer)
        for record in records
    ]

    if args.pooling == "avg":
        embeddings = np.asarray(
            [average_sentence_embedding(model, tokens, np) for tokens in tokenized_sentences],
            dtype=np.float32,
        )
    else:
        token_probabilities = compute_token_probabilities(tokenized_sentences)
        embeddings = np.asarray(
            [
                sif_sentence_embedding(
                    model,
                    tokens,
                    token_probabilities,
                    args.sif_a,
                    np,
                )
                for tokens in tokenized_sentences
            ],
            dtype=np.float32,
        )
        if args.sif_remove_pc:
            embeddings = remove_first_principal_component(embeddings, np)

    output_path = Path(args.output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.suffix == ".npz":
        write_npz(
            output_path,
            records,
            embeddings,
            args.id_column,
            args.label_column,
            args.text_column,
            np,
        )
    elif output_path.suffix == ".tsv":
        write_tsv(
            output_path,
            records,
            embeddings,
            args.id_column,
            args.label_column,
            args.text_column,
            args.include_text,
        )
    else:
        raise ValueError("Output file must end with .npz or .tsv")


if __name__ == "__main__":
    main()
