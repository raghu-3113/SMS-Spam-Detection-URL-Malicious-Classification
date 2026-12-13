"""Offline, evaluation-only adaptation of PhiUSIIL. Never request a sample URL."""

import csv
import hashlib
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

from .features import ROOT, URL_WIDTH, normalize_counts, url_counts

SOURCE_SHA256 = "a236549cd369cd80bd478ff8e1779cbf44c58d5c3f79f7a51a1adbed7d06d1c6"
BENCHMARK = ROOT / "evaluation" / "phiusiil_counts.csv"
BENCHMARK_SHA256 = "83983ff23e02fb249f09a2771fc6f8643351e7f4258b5e2890d1d85a316d9ade"
PER_CLASS = 500
HEADER = ["malicious"] + [f"feature_{i}" for i in range(URL_WIDTH)]


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_benchmark(source, destination):
    """Pick the lowest hash ranks with unique hostnames and balanced labels."""
    if file_digest(source) != SOURCE_SHA256:
        raise ValueError("Expected the documented UCI CSV snapshot.")
    with source.open(encoding="utf-8-sig", newline="") as f:
        records = [(r["URL"], r["label"]) for r in csv.DictReader(f)]
    if Counter(label for _, label in records) != {"0": 100945, "1": 134850}:
        raise ValueError("Unexpected source labels.")
    records.sort(key=lambda row: hashlib.sha256(row[0].encode()).digest())
    seen = set()
    sizes = Counter()
    selected = []
    for value, label in records:
        # UCI 1 = legitimate, 0 = phishing. The app uses 0 = normal.
        target = 1 - int(label)
        if sizes[target] >= PER_CLASS:
            continue
        try:
            features = url_counts(value)
        except ValueError:
            continue
        host = urlsplit(value).hostname.rstrip(".")
        if host in seen:
            continue
        seen.add(host)
        selected.append([target] + features)
        sizes[target] += 1
        if len(selected) == 2 * PER_CLASS:
            break
    if len(selected) != 2 * PER_CLASS:
        raise ValueError("Insufficient eligible URLs.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", newline="", encoding="ascii") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(HEADER)
        writer.writerows(selected)


def benchmark_rows(path=BENCHMARK):
    if file_digest(path) != BENCHMARK_SHA256:
        raise ValueError("URL benchmark checksum mismatch.")
    features, labels = [], []
    with path.open(encoding="ascii", newline="") as f:
        rows = csv.reader(f)
        if next(rows, None) != HEADER:
            raise ValueError("Unexpected URL feature columns.")
        for row in rows:
            label, *counts = map(int, row)
            features.append(normalize_counts(counts))
            labels.append(label)
    if Counter(labels) != {0: PER_CLASS, 1: PER_CLASS}:
        raise ValueError("Unexpected benchmark class sizes.")
    return features, labels
