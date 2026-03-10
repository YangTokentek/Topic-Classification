from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


LATIN_OR_DIGIT_RE = re.compile(r"[A-Za-z0-9]+")
HAN_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")


@dataclass
class TsvRecord:
    source_file: str
    row_number: int
    values: dict[str, str]


@dataclass
class EmbeddingDataset:
    embeddings: Any
    labels: list[str]
    ids: list[str]
    source_files: list[str]
    row_numbers: list[int]
    texts: list[str]


def read_tsv_records(paths: Iterable[str | Path]) -> list[TsvRecord]:
    records: list[TsvRecord] = []
    for path in paths:
        file_path = Path(path)
        with file_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            if reader.fieldnames is None:
                raise ValueError(f"{file_path} is missing a header row.")
            for row_number, row in enumerate(reader, start=1):
                records.append(
                    TsvRecord(
                        source_file=file_path.name,
                        row_number=row_number,
                        values={key: value or "" for key, value in row.items()},
                    )
                )
    return records


def tokenize_text(text: str, strategy: str = "zh_char") -> list[str]:
    if strategy == "whitespace":
        return text.split()

    if strategy != "zh_char":
        raise ValueError(f"Unsupported tokenization strategy: {strategy}")

    tokens: list[str] = []
    current_latin: list[str] = []

    def flush_latin() -> None:
        if current_latin:
            tokens.append("".join(current_latin).lower())
            current_latin.clear()

    for char in text:
        if HAN_CHAR_RE.fullmatch(char):
            flush_latin()
            tokens.append(char)
            continue

        if LATIN_OR_DIGIT_RE.fullmatch(char):
            current_latin.append(char)
            continue

        flush_latin()

    flush_latin()
    return tokens


def require_column(records: list[TsvRecord], column_name: str) -> None:
    if not records:
        return
    if column_name not in records[0].values:
        raise ValueError(
            f"Column '{column_name}' not found. Available columns: "
            f"{', '.join(records[0].values.keys())}"
        )


def load_embedding_dataset(path: str | Path) -> EmbeddingDataset:
    file_path = Path(path)
    if file_path.suffix == ".npz":
        return _load_npz_embeddings(file_path)
    if file_path.suffix == ".tsv":
        return _load_tsv_embeddings(file_path)
    raise ValueError(f"Unsupported embedding file: {file_path}")


def extract_label_sequence(
    tsv_path: str | Path,
    label_column: str = "category",
) -> list[str]:
    records = read_tsv_records([tsv_path])
    require_column(records, label_column)
    return [record.values[label_column] for record in records]


def _load_npz_embeddings(path: Path) -> EmbeddingDataset:
    try:
        import numpy as np
    except ImportError as exc:
        raise SystemExit(
            "numpy is required to read embedding files. Run `pip install -r requirements.txt` first."
        ) from exc

    data = np.load(path, allow_pickle=True)
    embeddings = np.asarray(data["embeddings"], dtype=np.float32)
    metadata = data["metadata"].tolist()
    return EmbeddingDataset(
        embeddings=embeddings,
        labels=[str(item.get("label", "")) for item in metadata],
        ids=[str(item.get("id", "")) for item in metadata],
        source_files=[str(item.get("source_file", "")) for item in metadata],
        row_numbers=[int(item.get("row_number", 0)) for item in metadata],
        texts=[str(item.get("text", "")) for item in metadata],
    )


def _load_tsv_embeddings(path: Path) -> EmbeddingDataset:
    try:
        import numpy as np
    except ImportError as exc:
        raise SystemExit(
            "numpy is required to read embedding files. Run `pip install -r requirements.txt` first."
        ) from exc

    embeddings: list[list[float]] = []
    labels: list[str] = []
    ids: list[str] = []
    source_files: list[str] = []
    row_numbers: list[int] = []
    texts: list[str] = []

    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if reader.fieldnames is None:
            raise ValueError(f"{path} is missing a header row.")
        for row in reader:
            embeddings.append(json.loads(row["embedding"]))
            labels.append(row.get("label", ""))
            ids.append(row.get("id", ""))
            source_files.append(row.get("source_file", ""))
            row_numbers.append(int(row.get("row_number", 0) or 0))
            texts.append(row.get("text", ""))

    return EmbeddingDataset(
        embeddings=np.asarray(embeddings, dtype=np.float32),
        labels=labels,
        ids=ids,
        source_files=source_files,
        row_numbers=row_numbers,
        texts=texts,
    )
