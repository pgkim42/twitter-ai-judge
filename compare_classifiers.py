# /// script
# requires-python = ">=3.11"
# dependencies = ["scikit-learn==1.8.0"]
# ///
"""Compare local character TF-IDF logistic regression against scored Jev reports."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
import unicodedata
from urllib.request import urlopen


LABELS = {"human": 0, "ai": 1}
DATASET_BASE = r"https://huggingface\.co/datasets/redasers/Unmasking-the-Imposters/resolve/[0-9a-f]{40}/gpt4o/"


def load_tweets(url):
    with urlopen(url, timeout=20) as response:
        rows = [json.loads(line) for line in response]
    for row in rows:
        if type(row["label"]) is not int or row["label"] not in (0, 1) or not row["text"].strip():
            raise ValueError(f"Invalid tweet row from {url}")
    return rows


def text_key(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def clean_training(train, validation, test):
    val_keys = {text_key(row["text"]) for row in validation}
    test_keys = {text_key(row["text"]) for row in test}
    if val_keys & test_keys:
        raise ValueError("Validation and test have overlapping tweet text")
    held_out = val_keys | test_keys
    return [row for row in train if text_key(row["text"]) not in held_out]


def match_scores(report, dataset_rows):
    samples = []
    seen = set()
    for result in report["results"]:
        row = result["row"]
        if type(row) is not int or not 1 <= row <= len(dataset_rows) or row in seen:
            raise ValueError(f"Invalid or repeated Jev report row: {row}")
        seen.add(row)
        tweet = dataset_rows[row - 1]
        score = result.get("aiScore")
        if LABELS.get(result["gold"]) != tweet["label"]:
            raise ValueError(f"Jev report label does not match dataset row {row}")
        if type(score) not in (float, int) or not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError(f"Missing or invalid aiScore on row {row}; regenerate the Jev report")
        samples.append((row, tweet["text"], tweet["label"], score))
    per_class = report["perClass"]
    if per_class < 1 or Counter(row[2] for row in samples) != {0: per_class, 1: per_class}:
        raise ValueError("Jev report does not contain the declared balanced sample")
    return samples


def measure(scores, labels, threshold):
    tp = fp = 0
    for score, gold in zip(scores, labels, strict=True):
        if threshold is not None and score >= threshold:
            tp += gold == 1
            fp += gold == 0
    ai = labels.count(1)
    human = labels.count(0)
    return {
        "aiDetected": tp, "humanFlagged": fp, "aiTotal": ai, "humanTotal": human,
        "aiRecall": tp / ai, "humanFalsePositiveRate": fp / human,
        "aiPrecision": tp / (tp + fp) if tp + fp else None,
    }


def choose_threshold(scores, labels, max_fpr):
    # Tied scores cross the threshold together. Prefer fewer false positives, then a stricter threshold.
    threshold = None
    best = (0, 0)
    for candidate in sorted(set(scores), reverse=True):
        measured = measure(scores, labels, candidate)
        rank = (measured["aiDetected"], -measured["humanFlagged"])
        if measured["humanFalsePositiveRate"] <= max_fpr and rank > best:
            threshold, best = candidate, rank
    return threshold


def fit_text_classifier(training):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    classifier = make_pipeline(
        TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=2, sublinear_tf=True),
        LogisticRegression(solver="liblinear", max_iter=1000, random_state=0),
    )
    return classifier.fit([row["text"] for row in training], [row["label"] for row in training])


def compare(validation_report, test_report, max_fpr):
    from sklearn import __version__ as sklearn_version
    from sklearn.metrics import roc_auc_score

    validation_url = validation_report["datasetUrl"]
    if not re.fullmatch(DATASET_BASE + r"val\.json", validation_url):
        raise ValueError("Expected a pinned Unmasking-the-Imposters GPT-4o validation report")
    base = validation_url.removesuffix("val.json")
    if (validation_report["split"], test_report["split"], test_report["datasetUrl"]) != (
        "validation", "test", base + "test.json"
    ):
        raise ValueError("Expected validation and independent test reports from the same dataset revision")
    for key in ("model", "binary", "binaryPrompt", "responseModels"):
        if validation_report[key] != test_report[key]:
            raise ValueError(f"Jev reports disagree on {key}")
    if not validation_report["binary"] or len(validation_report["responseModels"]) != 1:
        raise ValueError("Expected binary Jev reports from one model")

    training_url = base + "train.json"
    train = load_tweets(training_url)
    validation = load_tweets(validation_url)
    test = load_tweets(test_report["datasetUrl"])
    val_sample = match_scores(validation_report, validation)
    test_sample = match_scores(test_report, test)
    training = clean_training(train, validation, test)
    classifier = fit_text_classifier(training)

    val_ids, val_texts, val_gold, val_jev = map(list, zip(*val_sample))
    test_ids, test_texts, test_gold, test_jev = map(list, zip(*test_sample))
    val_local = classifier.predict_proba(val_texts)[:, 1].tolist()
    test_local = classifier.predict_proba(test_texts)[:, 1].tolist()

    models = {}
    for name, val_scores, test_scores in (("jev", val_jev, test_jev), ("charTfidf", val_local, test_local)):
        threshold = choose_threshold(val_scores, val_gold, max_fpr)
        models[name] = {
            "threshold": threshold,
            "validation": measure(val_scores, val_gold, threshold),
            "test": {**measure(test_scores, test_gold, threshold), "rocAuc": float(roc_auc_score(test_gold, test_scores))},
        }

    def rows(ids, gold, jev, local):
        return [{"row": i, "gold": y, "jevAiScore": j, "charTfidfAiScore": s}
                for i, y, j, s in zip(ids, gold, jev, local, strict=True)]

    return {
        "trainingUrl": training_url,
        "trainingRows": len(training), "excludedTrainOverlap": len(train) - len(training),
        "sklearnVersion": sklearn_version,
        "jevModel": validation_report["responseModels"][0], "jevPrompt": validation_report["binaryPrompt"],
        "validationMaxFpr": max_fpr, "models": models,
        "samples": {"validation": rows(val_ids, val_gold, val_jev, val_local),
                    "test": rows(test_ids, test_gold, test_jev, test_local)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("validation_report", type=Path, help="Binary Jev JSON for validation, including aiScore")
    parser.add_argument("test_report", type=Path, help="Binary Jev JSON for test, including aiScore")
    parser.add_argument("--max-fpr", type=float, default=0.02, help="Validation false-positive limit (default: 0.02)")
    args = parser.parse_args()
    if not 0 <= args.max_fpr <= 1:
        parser.error("--max-fpr must be between 0 and 1")
    try:
        result = compare(json.loads(args.validation_report.read_text()), json.loads(args.test_report.read_text()), args.max_fpr)
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
