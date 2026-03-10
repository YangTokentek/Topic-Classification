from __future__ import annotations

import argparse
import tempfile
from collections import Counter
from pathlib import Path

from utils import read_tsv_records, require_column, tokenize_text


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train FastText word embeddings from one or more TSV files."
    )
    parser.add_argument("input_files", nargs="+", help="Input TSV files.")
    parser.add_argument(
        "--text-column",
        default="text",
        help="Column containing the sentence text. Default: text",
    )
    parser.add_argument(
        "--tokenizer",
        choices=["zh_char", "whitespace"],
        default="zh_char",
        help="Tokenization strategy. Default: zh_char",
    )
    parser.add_argument(
        "--dim",
        type=int,
        default=100,
        help="Embedding dimension. Default: 100",
    )
    parser.add_argument(
        "--epoch",
        type=int,
        default=10,
        help="Training epochs. Default: 10",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=0.05,
        help="Learning rate. Default: 0.05",
    )
    parser.add_argument(
        "--ws",
        type=int,
        default=5,
        help="Context window size. Default: 5",
    )
    parser.add_argument(
        "--min-count",
        type=int,
        default=1,
        help="Minimum token count. Default: 1",
    )
    parser.add_argument(
        "--minn",
        type=int,
        default=0,
        help="Minimum character n-gram length. Default: 0",
    )
    parser.add_argument(
        "--maxn",
        type=int,
        default=0,
        help="Maximum character n-gram length. Default: 0",
    )
    parser.add_argument(
        "--neg",
        type=int,
        default=5,
        help="Number of negatives sampled. Default: 5",
    )
    parser.add_argument(
        "--thread",
        type=int,
        default=1,
        help="Training threads. Default: 1",
    )
    parser.add_argument(
        "--output-model",
        required=True,
        help="Path to save the FastText .bin model.",
    )
    parser.add_argument(
        "--output-vectors",
        help="Optional path to save text vectors with model.get_words().",
    )
    parser.add_argument(
        "--backend",
        choices=["auto", "fasttext", "svd"],
        default="auto",
        help="Embedding training backend. Default: auto",
    )
    return parser


def write_training_corpus(input_files: list[str], text_column: str, tokenizer: str) -> str:
    records = read_tsv_records(input_files)
    require_column(records, text_column)

    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False) as handle:
        for record in records:
            tokens = tokenize_text(record.values[text_column], strategy=tokenizer)
            if tokens:
                handle.write(" ".join(tokens))
                handle.write("\n")
        return handle.name


def save_vectors(model, output_path: str) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    words = model.get_words()
    dim = model.get_dimension()
    with path.open("w", encoding="utf-8") as handle:
        handle.write(f"{len(words)} {dim}\n")
        for word in words:
            vector = model.get_word_vector(word)
            vector_str = " ".join(f"{value:.8f}" for value in vector)
            handle.write(f"{word} {vector_str}\n")


def save_svd_model(token_vectors, output_model: str, output_vectors: str | None) -> None:
    try:
        import numpy as np
    except ImportError as exc:
        raise SystemExit(
            "numpy is required to save SVD embeddings. Run `pip install -r requirements.txt` first."
        ) from exc

    model_path = Path(output_model)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    tokens = np.array(sorted(token_vectors.keys()), dtype=object)
    vectors = np.asarray([token_vectors[token] for token in tokens], dtype=np.float32)
    np.savez_compressed(model_path, backend="svd", tokens=tokens, vectors=vectors)

    if output_vectors:
        path = Path(output_vectors)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            handle.write(f"{len(tokens)} {vectors.shape[1]}\n")
            for token, vector in zip(tokens, vectors):
                vector_str = " ".join(f"{value:.8f}" for value in vector)
                handle.write(f"{token} {vector_str}\n")


def train_svd_embeddings(input_files: list[str], text_column: str, tokenizer: str, dim: int):
    try:
        import numpy as np
        from scipy.sparse import csr_matrix
        from sklearn.decomposition import TruncatedSVD
    except ImportError as exc:
        raise SystemExit(
            "numpy, scipy, and scikit-learn are required for the SVD backend."
        ) from exc

    records = read_tsv_records(input_files)
    require_column(records, text_column)
    tokenized_sentences = [
        tokenize_text(record.values[text_column], strategy=tokenizer) for record in records
    ]

    token_counts = Counter(token for sentence in tokenized_sentences for token in sentence)
    vocab = {token: index for index, (token, _) in enumerate(sorted(token_counts.items()))}
    if not vocab:
        raise SystemExit("No tokens found in the input data.")

    row_indices: list[int] = []
    col_indices: list[int] = []
    values: list[float] = []
    for sentence_index, sentence_tokens in enumerate(tokenized_sentences):
        sentence_counts = Counter(sentence_tokens)
        for token, count in sentence_counts.items():
            row_indices.append(sentence_index)
            col_indices.append(vocab[token])
            values.append(float(count))

    sentence_token_matrix = csr_matrix(
        (values, (row_indices, col_indices)),
        shape=(len(tokenized_sentences), len(vocab)),
        dtype=np.float32,
    )
    token_sentence_matrix = sentence_token_matrix.transpose()
    actual_dim = max(1, min(dim, token_sentence_matrix.shape[0] - 1, token_sentence_matrix.shape[1] - 1))
    svd = TruncatedSVD(n_components=actual_dim, random_state=42)
    token_embeddings = svd.fit_transform(token_sentence_matrix)
    token_embeddings = np.nan_to_num(token_embeddings, nan=0.0, posinf=0.0, neginf=0.0)
    return {
        token: token_embeddings[index]
        for token, index in vocab.items()
    }


def main() -> None:
    args = build_parser().parse_args()
    if args.backend in {"auto", "fasttext"}:
        try:
            import fasttext
        except ImportError:
            fasttext = None

        if fasttext is not None:
            corpus_path = write_training_corpus(args.input_files, args.text_column, args.tokenizer)
            try:
                model = fasttext.train_unsupervised(
                    input=corpus_path,
                    model="skipgram",
                    dim=args.dim,
                    epoch=args.epoch,
                    lr=args.lr,
                    ws=args.ws,
                    minCount=args.min_count,
                    minn=args.minn,
                    maxn=args.maxn,
                    neg=args.neg,
                    thread=args.thread,
                )
                model_path = Path(args.output_model)
                model_path.parent.mkdir(parents=True, exist_ok=True)
                model.save_model(str(model_path))
                if args.output_vectors:
                    save_vectors(model, args.output_vectors)
                print("backend=fasttext")
                return
            except RuntimeError as exc:
                if args.backend == "fasttext":
                    raise
                print(f"fasttext_failed={exc}")

        elif args.backend == "fasttext":
            raise SystemExit(
                "fasttext is not installed. Run `pip install -r requirements.txt` first."
            )

    token_vectors = train_svd_embeddings(
        args.input_files,
        args.text_column,
        args.tokenizer,
        args.dim,
    )
    save_svd_model(token_vectors, args.output_model, args.output_vectors)
    print("backend=svd")


if __name__ == "__main__":
    main()
