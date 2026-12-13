"""Explicit offline training and assessment. Web requests only read reports."""

import hashlib
import json
import pickle
from pathlib import Path

from .benchmark import BENCHMARK, benchmark_rows, file_digest
from .features import LANGUAGES, SEED, SMS_CSV, read_messages, split_messages
from .inference import (
    MODEL_FILES,
    classifier,
    embed,
    expected_digest,
    model_dir,
    predict,
)

DATA = {"sms": SMS_CSV, "url": BENCHMARK}
TASKS = {"sms": ("English SMS", "Hindi SMS"), "url": ("URL · PhiUSIIL",)}
METRICS = ("Accuracy", "Macro precision", "Macro recall", "Macro F1")


def score(y, predictions):
    from sklearn.metrics import (
        accuracy_score,
        confusion_matrix,
        precision_recall_fscore_support,
    )

    precision, recall, f1, _ = precision_recall_fscore_support(
        y, predictions, labels=[0, 1], average="macro", zero_division=0
    )
    values = [accuracy_score(y, predictions), precision, recall, f1]
    return {
        "percent": [round(float(n) * 100, 3) for n in values],
        "matrix": confusion_matrix(y, predictions, labels=[0, 1]).tolist(),
        "count": len(y),
    }


def train_and_evaluate(train, test, factory):
    """Fit a separate forest for each language on the shared training indices."""
    models, results = [], []
    for column, language in enumerate(LANGUAGES):
        x_train = embed([row[column] for row in train], language)
        x_test = embed([row[column] for row in test], language)
        model = factory(n_estimators=100, random_state=SEED, n_jobs=1)
        model.fit(x_train, [row[2] for row in train])
        results.append(score([row[2] for row in test], predict(model, x_test)))
        models.append(model)
    return models, results


def write_report(directory, task, model_hash, results):
    record = {
        "schema": 1,
        "task": task,
        "model": model_hash,
        "dataset": file_digest(DATA[task]),
        "results": results,
    }
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / (task + "-report.json")).open("x", encoding="utf-8") as f:
        json.dump(record, f, indent=2)


def train_sms(directory):
    """Only called by the explicit CLI. Refuse to overwrite existing output."""
    from sklearn.ensemble import RandomForestClassifier

    directory = Path(directory)
    if directory.exists():
        raise FileExistsError("Choose a new output directory.")
    train, test = split_messages(read_messages())
    models, results = train_and_evaluate(train, test, RandomForestClassifier)
    content = pickle.dumps(models, protocol=4)
    digest = hashlib.sha256(content).hexdigest()
    directory.mkdir(parents=True, exist_ok=False)
    with (directory / MODEL_FILES["sms"]).open("xb") as f:
        f.write(content)
    write_report(directory, "sms", digest, results)
    return digest


def evaluate_url():
    features, labels = benchmark_rows()
    predictions = predict(classifier("url"), features)
    result = score(labels, predictions)
    write_report(model_dir(), "url", expected_digest("url"), [result])
    return result


def reports(task):
    """Show only complete reports matching configured model and dataset digests."""
    digest = expected_digest(task)
    if len(digest) != 64:
        return []
    try:
        path = model_dir() / (task + "-report.json")
        record = json.loads(path.read_text(encoding="utf-8"))
        if (
            record["schema"] != 1
            or record["task"] != task
            or record["model"] != digest
            or record["dataset"] != file_digest(DATA[task])
            or len(record["results"]) != len(TASKS[task])
        ):
            return []
        rows = []
        for name, result in zip(TASKS[task], record["results"]):
            values = result["percent"]
            matrix = result["matrix"]
            if (
                len(values) != 4
                or not all(0 <= n <= 100 for n in values)
                or len(matrix) != 2
                or any(len(row) != 2 for row in matrix)
                or any(type(n) is not int or n < 0 for row in matrix for n in row)
                or sum(map(sum, matrix)) != result["count"]
                or result["count"] < 1
            ):
                return []
            rows.append(
                {
                    "name": name,
                    "metrics": list(zip(METRICS, values)),
                    "matrix": matrix,
                    "count": result["count"],
                }
            )
        return rows
    except (OSError, TypeError, KeyError, ValueError):
        return []
