# /// script
# requires-python = ">=3.11"
# dependencies = ["scikit-learn==1.8.0"]
# ///
"""Compare original and expanded badge classifiers without tuning on evaluation samples."""

import argparse
from collections import Counter
import csv
import hashlib
from io import TextIOWrapper
import json
import math
from pathlib import Path
import random
from urllib.request import urlopen
from zipfile import ZipFile

from compare_classifiers import clean_training, choose_threshold, fit_text_classifier, load_tweets, measure, text_key

AUTEXT_URL = (
    "https://huggingface.co/datasets/symanto/autextification2023/resolve/"
    "737e99bb54a938366b8b2be72db520ae97fac03d/data/train/subtask_1/en/train.tsv"
)
SEED = 20261202
SENTIMENT_TRAIN = 1500
SENTIMENT_CALIBRATION = 1000
SENTIMENT_TEST = 1000
AUTEXT_PER_GENERATOR = 500
AUTEXT_GENERATORS = tuple("ABCDEF")


def sample_sentiment(candidates, count, used_authors, used_texts):
    selected = []
    for row in candidates:
        author, key = row["author"], text_key(row["text"])
        if not author or not key or author in used_authors or key in used_texts:
            continue
        used_authors.add(author)
        used_texts.add(key)
        selected.append(row)
        if len(selected) == count:
            return selected
    raise ValueError(f"Not enough distinct Sentiment140 rows: got {len(selected)} of {count}")


def read_sentiment_partitions(path, prior, excluded):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != prior["archiveSha256"]:
            raise ValueError("Sentiment140 archive does not match the previous evaluation")
    old_rows = {r["sourceRow"]: r for r in prior["rows"]}
    candidate_order = random.Random(SEED).sample(range(1, prior["sourceRows"] + 1), 18000)
    needed = set(candidate_order) | old_rows.keys()
    found = {}
    with ZipFile(path) as archive, archive.open(prior["archiveMember"]) as raw:
        for source_row, fields in enumerate(csv.reader(TextIOWrapper(raw, encoding="latin-1", newline="")), 1):
            if source_row in needed:
                _, tweet_id, _, _, author, text = fields
                found[source_row] = dict(row=source_row, id=tweet_id, author=author.strip().casefold(), text=text, label=0)
    if len(found) != len(needed):
        raise ValueError("Missing sampled Sentiment140 rows")
    old = [found[i] for i in old_rows]
    authors = {r["author"] for r in old}
    if len(authors) != len(old) or any(r["id"] != old_rows[r["row"]]["tweetId"] for r in old):
        raise ValueError("Could not reconstruct the original Sentiment140 sample")
    used_texts = excluded | {text_key(r["text"]) for r in old}
    eligible = [found[i] for i in candidate_order if i not in old_rows]
    # Reserve evaluation/threshold data before drawing training rows.
    fresh = sample_sentiment(eligible, SENTIMENT_TEST, authors, used_texts)
    calibration = sample_sentiment(eligible, SENTIMENT_CALIBRATION, authors, used_texts)
    training = sample_sentiment(eligible, SENTIMENT_TRAIN, authors, used_texts)
    return old, fresh, calibration, training


def read_autext_training(excluded):
    with urlopen(AUTEXT_URL, timeout=30) as source:
        reader = csv.DictReader(TextIOWrapper(source, encoding="utf-8-sig", newline=""), delimiter="\t")
        rows = [r for r in reader if r["domain"] == "tweets"]
    random.Random(SEED).shuffle(rows)
    quotas = {"NO-MODEL": SENTIMENT_TRAIN, **{key: AUTEXT_PER_GENERATOR for key in AUTEXT_GENERATORS}}
    used = set(excluded)
    selected = []
    for row in rows:
        group, text = row["model"], row["text"]
        expected = "human" if group == "NO-MODEL" else "generated"
        if group not in quotas or row["label"] != expected:
            raise ValueError("Unexpected label/generator in the pinned AuTexTification tweet split")
        key = text_key(text)
        if not key or key in used or quotas[group] == 0:
            continue
        selected.append(dict(text=text, label=int(expected == "generated"), generator=group))
        used.add(key)
        quotas[group] -= 1
        if not any(quotas.values()):
            return selected
    raise ValueError(f"Not enough unique AuTexTification rows: {quotas}")


def labels_of(rows):
    return [r["label"] for r in rows]


def score(model, rows):
    return model.predict_proba([r["text"] for r in rows])[:, 1].tolist()


def human_summary(scores, threshold):
    count = sum(threshold is not None and s >= threshold for s in scores)
    return {"humanTotal": len(scores), "humanFlagged": count, "humanFalsePositiveRate": count / len(scores)}


def run(sentiment_zip, previous, frozen):
    from sklearn import __version__ as sklearn_version
    from sklearn.metrics import roc_auc_score

    train, validation, test = (load_tweets(frozen["datasetBase"] + name) for name in ("train.json", "val.json", "test.json"))
    original = clean_training(train, validation, test)
    if len(original) != frozen["trainingRows"] or previous["frozenThreshold"] != frozen["threshold"]:
        raise ValueError("Baseline training or threshold differs from the saved result")
    gpt_keys = {text_key(r["text"]) for rows in (train, validation, test) for r in rows}
    old, fresh, calibration, sent_train = read_sentiment_partitions(sentiment_zip, previous, gpt_keys)
    external_keys = {text_key(r["text"]) for rows in (old, fresh, calibration, sent_train) for r in rows}
    autext = read_autext_training(gpt_keys | external_keys)
    expanded = original + sent_train + autext

    baseline = fit_text_classifier(original)
    augmented = fit_text_classifier(expanded)
    previous_scores = {r["sourceRow"]: r["score"] for r in previous["rows"]}
    old_scores = score(baseline, old)
    expanded_old_scores = score(augmented, old)
    fresh_scores = score(baseline, fresh)
    expanded_fresh_scores = score(augmented, fresh)
    if any(not math.isclose(s, previous_scores[r["row"]], rel_tol=1e-10, abs_tol=1e-12)
           for s, r in zip(old_scores, old, strict=True)):
        raise ValueError("Did not reproduce the previous 1,000 Sentiment140 scores")

    def evaluate(model, previous_sample_scores, fresh_sample_scores):
        val_scores = score(model, validation)
        cal_scores = score(model, calibration)
        # Require zero false badges on both calibration sources, maximize GPT-4o validation recall.
        threshold = choose_threshold(val_scores + cal_scores, labels_of(validation) + labels_of(calibration), 0)
        test_score = score(model, test)
        measures = dict(
            threshold=threshold,
            validation=measure(val_scores, labels_of(validation), threshold),
            sentimentCalibration=human_summary(cal_scores, threshold),
            gpt4oTest={**measure(test_score, labels_of(test), threshold), "rocAuc": float(roc_auc_score(labels_of(test), test_score))},
            sentimentPrevious=human_summary(previous_sample_scores, threshold),
            sentimentFresh=human_summary(fresh_sample_scores, threshold),
        )
        if measures["validation"]["humanFlagged"] or measures["sentimentCalibration"]["humanFlagged"]:
            raise ValueError("Calibration failed the zero false badge criterion")
        return measures

    prior_threshold = frozen["threshold"]
    original_recalibrated = evaluate(baseline, old_scores, fresh_scores)
    expanded_recalibrated = evaluate(augmented, expanded_old_scores, expanded_fresh_scores)
    expanded_threshold = expanded_recalibrated["threshold"]
    previous_badges = {r["row"] for r, s in zip(old, old_scores, strict=True) if s >= prior_threshold}
    expanded_badges = {r["row"] for r, s in zip(old, expanded_old_scores, strict=True)
                       if expanded_threshold is not None and s >= expanded_threshold}
    return {
        "sources": {"benchmark": frozen["datasetBase"], "sentiment140": previous["archiveUrl"], "autextification": AUTEXT_URL,
                    "autextificationLicense": "CC BY-NC-SA 4.0"},
        "samplingSeed": SEED, "sklearnVersion": sklearn_version,
        "training": {"originalRows": len(original), "expandedRows": len(expanded),
                     "addedHumanSentiment140": len(sent_train),
                     "addedAutextificationByGenerator": dict(Counter(r["generator"] for r in autext))},
        "models": {"originalFrozen": {
                        "threshold": prior_threshold,
                        "gpt4oTest": frozen["test"],
                        "sentimentPrevious": human_summary(old_scores, prior_threshold),
                        "sentimentFresh": human_summary(fresh_scores, prior_threshold),
                    },
                    "originalRecalibrated": original_recalibrated,
                    "expandedRecalibrated": expanded_recalibrated},
        "sentimentFreshSourceRows": [r["row"] for r in fresh],
        "sentimentPreviousBadgeChanges": {
            "removedRows": sorted(previous_badges - expanded_badges),
            "retainedRows": sorted(previous_badges & expanded_badges),
            "newRows": sorted(expanded_badges - previous_badges),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sentiment_zip", type=Path)
    parser.add_argument("--previous", type=Path, default=Path("sentiment140-badge-1000.json"))
    args = parser.parse_args()
    previous = json.loads(args.previous.read_text())
    frozen = json.loads(Path(previous["frozenPolicyReport"]).read_text())
    print(json.dumps(run(args.sentiment_zip, previous, frozen), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
