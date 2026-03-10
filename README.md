# Assignment 3: Topic Classification

## Overview

This repository implements a topic-classification pipeline for the Chinese `sib200` dataset.

The repository includes:

- token embedding training from one or more `.tsv` files
- sentence embedding generation with either average pooling or SIF
- a logistic-regression classifier for embedding-based evaluation
- a PyTorch feed-forward classifier
- evaluation scripts for test-set metrics, confusion matrices, and prediction export

The dataset format used in this project is:

`index_id	category	text`

For Chinese tokenization, the default rule is:

- each Han character is treated as one token
- contiguous Latin letters and digits are kept as one token and lowercased
- punctuation and whitespace are ignored

## Repository Structure

```text
assignment3-topic-classification/
├── data/
│   ├── train.tsv
│   ├── dev.tsv
│   ├── test.tsv
│   └── labels.txt
├── src/
│   ├── utils.py
│   ├── train_fasttext.py
│   ├── make_sentence_embeddings.py
│   ├── train_classifier.py
│   ├── train_ffnn.py
│   ├── evaluate.py
│   └── evaluate_ffnn.py
├── models/
├── outputs/
├── README.md
├── requirements.txt
└── transcript.txt
```

## Setup

Create a virtual environment and install dependencies:

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

## 1. Train Token Embeddings

The script below trains token embeddings from any number of `.tsv` files.

```bash
.venv/bin/python src/train_fasttext.py \
  data/train.tsv data/dev.tsv data/test.tsv \
  --output-model models/token_embeddings_svd.npz \
  --output-vectors models/token_embeddings_svd.vec \
  --dim 100 \
  --backend svd
```

Important arguments:

- `input_files`: one or more `.tsv` files
- `--dim`: embedding dimension
- `--output-model`: output model file
- `--output-vectors`: optional exported text vectors
- `--backend`: `fasttext`, `svd`, or `auto`

Note: the fully verified run in this repository used `--backend svd`, because native `fasttext` training produced `NaN` errors under the local Python 3.14 environment.

## 2. Build Sentence Embeddings

### 2.1 Average pooling

This script converts `.tsv` rows into sentence embeddings by averaging token vectors.

```bash
.venv/bin/python src/make_sentence_embeddings.py \
  data/train.tsv \
  --model models/token_embeddings_svd.npz \
  --output-file outputs/train_embeddings.npz
```

Repeat for development and test data:

```bash
.venv/bin/python src/make_sentence_embeddings.py data/dev.tsv \
  --model models/token_embeddings_svd.npz \
  --output-file outputs/dev_embeddings.npz

.venv/bin/python src/make_sentence_embeddings.py data/test.tsv \
  --model models/token_embeddings_svd.npz \
  --output-file outputs/test_embeddings.npz
```

Important arguments:

- `input_files`: one or more `.tsv` files
- `--model`: token embedding model (`.bin` or `.npz`)
- `--output-file`: output sentence embedding file (`.npz` or `.tsv`)
- `--tokenizer`: `zh_char` or `whitespace`

### 2.2 SIF sentence embeddings

The same script also supports SIF (Smooth Inverse Frequency) as an alternative sentence embedding method.

```bash
.venv/bin/python src/make_sentence_embeddings.py data/train.tsv \
  --model models/token_embeddings_svd.npz \
  --output-file outputs/train_embeddings_sif.npz \
  --pooling sif \
  --sif-a 1e-3 \
  --sif-remove-pc
```

Repeat for development and test data:

```bash
.venv/bin/python src/make_sentence_embeddings.py data/dev.tsv \
  --model models/token_embeddings_svd.npz \
  --output-file outputs/dev_embeddings_sif.npz \
  --pooling sif \
  --sif-a 1e-3 \
  --sif-remove-pc

.venv/bin/python src/make_sentence_embeddings.py data/test.tsv \
  --model models/token_embeddings_svd.npz \
  --output-file outputs/test_embeddings_sif.npz \
  --pooling sif \
  --sif-a 1e-3 \
  --sif-remove-pc
```

Implemented SIF procedure:

- tokenize each sentence
- estimate token probabilities from the input corpus being embedded
- weight each token vector by `a / (a + p(w))`
- average the weighted token vectors
- optionally remove the first principal component with `--sif-remove-pc`

Important SIF arguments:

- `--pooling sif`
- `--sif-a`
- `--sif-remove-pc`

## 3. Train and Evaluate Logistic Regression

### Average-pooling embeddings

Train:

```bash
.venv/bin/python src/train_classifier.py \
  --train-file outputs/train_embeddings.npz \
  --dev-file outputs/dev_embeddings.npz \
  --output-model models/logreg.pkl
```

Evaluate:

```bash
.venv/bin/python src/evaluate.py \
  --model models/logreg.pkl \
  --input-file outputs/test_embeddings.npz \
  --output-json outputs/test_metrics.json \
  --output-predictions outputs/test_predictions.tsv
```

Observed result from one run:

- test accuracy: `0.5931`
- test macro F1: `0.5835`

### SIF embeddings

Train:

```bash
.venv/bin/python src/train_classifier.py \
  --train-file outputs/train_embeddings_sif.npz \
  --dev-file outputs/dev_embeddings_sif.npz \
  --output-model models/logreg_sif.pkl
```

Evaluate:

```bash
.venv/bin/python src/evaluate.py \
  --model models/logreg_sif.pkl \
  --input-file outputs/test_embeddings_sif.npz \
  --output-json outputs/test_metrics_sif.json \
  --output-predictions outputs/test_predictions_sif.tsv
```

Observed result from one run:

- test accuracy: `0.6471`
- test macro F1: `0.6389`

In this setup, SIF performed better than plain average pooling.

## 4. Train the PyTorch Feed-Forward Model

The PyTorch classifier reads a training `.tsv` file and the corresponding sentence embeddings, then trains a feed-forward network built from `Linear` layers.

Recommended architecture used here:

- 2 hidden layers
- `ReLU` activations
- `CrossEntropyLoss`
- `Adam` optimizer

Training command:

```bash
MPLCONFIGDIR=.mplconfig MPLBACKEND=Agg .venv/bin/python src/train_ffnn.py \
  --train-tsv data/train.tsv \
  --train-embeddings outputs/train_embeddings.npz \
  --dev-tsv data/dev.tsv \
  --dev-embeddings outputs/dev_embeddings.npz \
  --output-model models/ffnn.pt \
  --epochs 20 \
  --batch-size 32 \
  --hidden-dims 256 128 \
  --learning-rate 0.001 \
  --dropout 0.2 \
  --plot-file models/ffnn_accuracy.png
```

Required configurable arguments requested by the assignment:

- `--epochs`
- `--batch-size`

Other useful arguments:

- `--hidden-dims`
- `--learning-rate`
- `--dropout`
- `--device`
- `--plot-file`

Validation support:

- if `--dev-tsv` and `--dev-embeddings` are provided, the script evaluates the validation set after every epoch
- it prints epoch-by-epoch training and validation accuracy
- it saves a PNG performance curve

Files produced by one run:

- model checkpoint: [models/ffnn.pt](/Users/young/assignment3-topic-classification/models/ffnn.pt)
- training history: [models/ffnn.pt.history.json](/Users/young/assignment3-topic-classification/models/ffnn.pt.history.json)
- performance curve: [models/ffnn_accuracy.png](/Users/young/assignment3-topic-classification/models/ffnn_accuracy.png)

## 5. Evaluate the PyTorch Feed-Forward Model

### Test-set evaluation

```bash
.venv/bin/python src/evaluate_ffnn.py \
  --model models/ffnn.pt \
  --input-tsv data/test.tsv \
  --input-embeddings outputs/test_embeddings.npz \
  --output-json outputs/ffnn_test_metrics.json \
  --output-predictions outputs/ffnn_test_predictions.tsv
```

Observed result from one run:

- test accuracy: `0.6765`
- test macro F1: `0.6445`

### Training-set evaluation

The saved model can also be evaluated on the training set:

```bash
.venv/bin/python src/evaluate_ffnn.py \
  --model models/ffnn.pt \
  --input-tsv data/train.tsv \
  --input-embeddings outputs/train_embeddings.npz
```

The script prints:

- accuracy
- macro F1
- confusion matrix

Observed training-set result from one run:

- training-set accuracy: `0.7917`
- training-set macro F1: `0.7487`

## 6. Confusion Matrix Discussion

The confusion matrix for the saved FFNN model shows that many predictions lie on the diagonal, so the model is learning non-random topic structure.

Classes that are handled relatively well include:

- `science/technology`
- `politics`
- `sports`
- `travel`

Classes that are more frequently confused include:

- `entertainment`
- `geography`
- `health`

These weaker classes are often confused with semantically broader categories such as `science/technology` or `travel`, which suggests that the sentence embedding space still mixes some topic boundaries.

## 7. Comparison to Chance

There are 7 topic labels in this dataset, so uniform random guessing would give expected accuracy of about:

`1 / 7 = 0.1429`

That is roughly `14.3%`.

Compared with that baseline:

- average-pooling logistic regression reached `59.3%`
- SIF logistic regression reached `64.7%`
- the FFNN reached `67.6%`

All of these results are far above chance, so the models are clearly learning from the observed data instead of guessing randomly.

## 8. Transcript

A terminal transcript of one complete run is included in:

- [transcript.txt](/Users/young/assignment3-topic-classification/transcript.txt)

It includes:

- dependency installation
- token embedding training
- sentence embedding generation
- FFNN training
- test-set evaluation
- training-set evaluation with confusion matrix
- SIF embedding generation and evaluation

## 9. Minimal End-to-End Run

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
.venv/bin/python src/train_fasttext.py data/train.tsv data/dev.tsv data/test.tsv --output-model models/token_embeddings_svd.npz --output-vectors models/token_embeddings_svd.vec --dim 100 --backend svd
.venv/bin/python src/make_sentence_embeddings.py data/train.tsv --model models/token_embeddings_svd.npz --output-file outputs/train_embeddings.npz
.venv/bin/python src/make_sentence_embeddings.py data/dev.tsv --model models/token_embeddings_svd.npz --output-file outputs/dev_embeddings.npz
.venv/bin/python src/make_sentence_embeddings.py data/test.tsv --model models/token_embeddings_svd.npz --output-file outputs/test_embeddings.npz
MPLCONFIGDIR=.mplconfig MPLBACKEND=Agg .venv/bin/python src/train_ffnn.py --train-tsv data/train.tsv --train-embeddings outputs/train_embeddings.npz --dev-tsv data/dev.tsv --dev-embeddings outputs/dev_embeddings.npz --output-model models/ffnn.pt --epochs 20 --batch-size 32 --hidden-dims 256 128 --learning-rate 0.001 --dropout 0.2 --plot-file models/ffnn_accuracy.png
.venv/bin/python src/evaluate_ffnn.py --model models/ffnn.pt --input-tsv data/test.tsv --input-embeddings outputs/test_embeddings.npz --output-json outputs/ffnn_test_metrics.json --output-predictions outputs/ffnn_test_predictions.tsv
```
