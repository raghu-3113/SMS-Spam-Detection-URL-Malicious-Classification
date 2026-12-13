"""Shared input contract for offline evaluation and web requests."""

import csv
import hashlib
import math
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
SMS_CSV = ROOT / "Dataset" / "data-en-hi-de-fr.csv"
LANGUAGES = ("English", "Hindi")
SEED = 42
# In the same order as the original get_features loop.
CHARACTERS = ".-/?=@&! ~,+*#$%"
URL_WIDTH = 5 * (1 + len(CHARACTERS))


def clean_message(text, language):
    if language not in LANGUAGES:
        raise ValueError("Choose English or Hindi.")
    text = unicodedata.normalize("NFC", text.strip())
    if language == "English":
        text = re.sub("[^a-z]+", " ", text.lower()).strip()
    return text


def read_messages(path=SMS_CSV):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def split_messages(rows):
    """Keep one pair per connected group sharing either normalized translation."""
    groups = {}
    neighbors = defaultdict(set)
    for row in rows:
        en = clean_message(row["text"], "English")
        hi = clean_message(row["text_hi"], "Hindi")
        label = row["labels"].strip().lower()
        if label not in ("ham", "spam"):
            raise ValueError("Unknown SMS label.")
        if not en or not hi:
            continue
        pair = (en, hi)
        y = int(label == "spam")
        if pair in groups and groups[pair] != y:
            raise ValueError("Conflicting labels for the same message.")
        groups[pair] = y
        neighbors[("en", en)].add(pair)
        neighbors[("hi", hi)].add(pair)

    # Traversal joins transitive matches too. Sorting fixes the representative
    # independently of file order and Python's randomized dictionary hashing.
    by_label = {0: [], 1: []}
    seen = set()
    for first in sorted(groups):
        if first in seen:
            continue
        label = groups[first]
        stack = [first]
        while stack:
            pair = stack.pop()
            if pair in seen:
                continue
            seen.add(pair)
            if groups[pair] != label:
                raise ValueError("Conflicting labels in a translation group.")
            stack.extend(neighbors.pop(("en", pair[0]), ()))
            stack.extend(neighbors.pop(("hi", pair[1]), ()))
        by_label[label].append((*first, label))

    def rank(sample):
        key = "{}\0{}\0{}".format(SEED, *sample[:2])
        return hashlib.sha256(key.encode()).digest()

    train, test = [], []
    for samples in by_label.values():
        if len(samples) < 2:
            raise ValueError("Each class needs at least two independent groups.")
        samples.sort(key=rank)
        size = max(1, round(len(samples) * 0.2))
        test.extend(samples[:size])
        train.extend(samples[size:])
    return train, test


def url_counts(value):
    if not value or len(value) > 4096 or any(ch.isspace() for ch in value):
        raise ValueError("Enter a complete HTTP or HTTPS URL without spaces.")
    try:
        parts = urlsplit(value)
        valid = (
            parts.scheme in ("http", "https")
            and parts.hostname
            and parts.username is None
            and parts.port != 0
        )
    except ValueError:
        valid = False
    if not valid or any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise ValueError("Enter a valid HTTP or HTTPS URL without credentials.")
    counts = []
    for field in (value, parts.netloc, parts.path, parts.query, parts.fragment):
        counts.append(len(field))
        counts.extend(field.count(ch) for ch in CHARACTERS)
    return counts


def normalize_counts(counts):
    if len(counts) != URL_WIDTH or any(n < 0 for n in counts):
        raise ValueError("Invalid URL features.")
    norm = math.sqrt(sum(n * n for n in counts))
    if not norm:
        raise ValueError("Empty URL features.")
    return [n / norm for n in counts]
