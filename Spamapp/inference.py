"""Load only the requested classifier, and only after verifying its bytes."""

import hashlib
import os
import pickle
import re
from functools import lru_cache
from pathlib import Path

from .features import (
    LANGUAGES,
    ROOT,
    URL_WIDTH,
    clean_message,
    normalize_counts,
    url_counts,
)

MODEL_FILES = {"sms": "models.pckl", "url": "xgb.txt"}


class ModelUnavailable(RuntimeError):
    """Missing, unverified or incompatible local model resources."""


def model_dir():
    return Path(os.environ.get("CLASSIFIER_DIR") or ROOT / "model")


def expected_digest(task):
    digest = os.environ.get(task.upper() + "_MODEL_SHA256", "").lower().strip()
    return digest if re.fullmatch("[0-9a-f]{64}", digest) else ""


@lru_cache(maxsize=2)
def _load(task, directory, digest):
    if len(digest) != 64:
        raise ModelUnavailable("No trusted digest configured.")
    try:
        content = (directory / MODEL_FILES[task]).read_bytes()
        if hashlib.sha256(content).hexdigest() != digest:
            raise ModelUnavailable("Classifier digest mismatch.")
        # Pickle is executable. The digest must come from a trusted external source.
        result = pickle.loads(content)
        if task == "sms":
            if not isinstance(result, (list, tuple)) or len(result) != 2:
                raise ModelUnavailable("Expected two SMS classifiers.")
            models = result
        else:
            models = [result]
            if getattr(result, "n_features_in_", URL_WIDTH) != URL_WIDTH:
                raise ModelUnavailable("Incorrect URL feature width.")
        if not all(callable(getattr(m, "predict", None)) for m in models):
            raise ModelUnavailable("Classifier does not support prediction.")
        return result
    except ModelUnavailable:
        raise
    except Exception as exc:
        raise ModelUnavailable("Classifier could not be loaded.") from exc


def classifier(task):
    return _load(task, model_dir(), expected_digest(task))


@lru_cache(maxsize=1)
def encoder():
    directory = os.environ.get("SMS_ENCODER_DIR")
    if not directory or not Path(directory).is_dir():
        raise ModelUnavailable("Provide a trusted local multilingual BERT snapshot.")
    try:
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(str(Path(directory).resolve()), device="cpu")
    except Exception as exc:
        raise ModelUnavailable("Could not initialize the SMS encoder.") from exc


def embed(messages, language):
    """One cleaning and embedding path for both fit and predict."""
    texts = [clean_message(text, language) for text in messages]
    if not texts or not all(texts):
        raise ValueError("Enter a message with usable text for this language.")
    try:
        import numpy as np

        vectors = np.asarray(encoder().encode(texts, convert_to_numpy=True))
        if (
            vectors.ndim != 2
            or vectors.shape[0] != len(texts)
            or not vectors.shape[1]
            or not np.isfinite(vectors).all()
        ):
            raise ModelUnavailable("The encoder returned invalid vectors.")
        return vectors
    except ModelUnavailable:
        raise
    except Exception as exc:
        raise ModelUnavailable("SMS encoding failed.") from exc


def predict(model, features):
    try:
        import numpy as np

        labels = np.asarray(model.predict(np.asarray(features)))
        if labels.shape != (len(features),) or not np.isin(labels, (0, 1)).all():
            raise ModelUnavailable("Invalid prediction output.")
        return labels.astype(int).tolist()
    except ModelUnavailable:
        raise
    except Exception as exc:
        raise ModelUnavailable("Prediction failed.") from exc


def classify_sms(message, language):
    if not clean_message(message, language):
        raise ValueError("Enter a message with usable text for this language.")
    model = classifier("sms")[LANGUAGES.index(language)]
    label = predict(model, embed([message], language))[0]
    return ("HAM", "SPAM")[label]


def classify_url(value):
    features = normalize_counts(url_counts(value))
    label = predict(classifier("url"), [features])[0]
    return ("Normal Link", "Malicious Link")[label]
