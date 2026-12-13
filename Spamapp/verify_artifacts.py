"""Inspect an extracted academic backup without loading executable pickles."""

import argparse
from pathlib import Path

from .benchmark import file_digest
from .inference import MODEL_FILES, expected_digest


def inspect_backup(directory):
    import numpy as np

    findings = []
    for task, name in MODEL_FILES.items():
        path = directory / name
        if not path.is_file():
            findings.append((name, "missing", False))
            continue
        digest = file_digest(path)
        expected = expected_digest(task)
        matched = bool(expected and expected == digest)
        status = (
            "checksum matched"
            if matched
            else "checksum mismatch"
            if expected
            else "no trusted checksum supplied"
        )
        findings.append((name, f"{status} SHA-256 {digest}", matched))

    arrays = {}
    for name in ("en_X.npy", "hi_X.npy", "Y.npy"):
        path = directory / name
        if not path.is_file():
            findings.append((name, "missing", False))
            continue
        try:
            array = np.load(path, mmap_mode="r", allow_pickle=False)
            if not isinstance(array, np.ndarray) or not array.size:
                raise ValueError("Empty or non-array data.")
            if name == "Y.npy":
                valid = array.ndim == 1 and np.isin(array, (0, 1)).all()
            else:
                valid = (
                    array.ndim == 2
                    and array.dtype.kind in "iuf"
                    and all(
                        np.isfinite(array[i : i + 512]).all() for i in range(0, len(array), 512)
                    )
                )
            findings.append(
                (name, f"shape={array.shape} dtype={array.dtype} valid={bool(valid)}", bool(valid))
            )
            if valid:
                arrays[name] = array.shape
        except (OSError, ValueError, TypeError, EOFError):
            findings.append((name, "unreadable or unsupported array", False))
    if len(arrays) == 3:
        aligned = arrays["en_X.npy"] == arrays["hi_X.npy"] and (
            arrays["Y.npy"][0] == arrays["en_X.npy"][0]
        )
        findings.append(("Array dimensions", "aligned" if aligned else "mismatch", aligned))
    return findings


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    findings = inspect_backup(parser.parse_args().directory)
    for name, description, _ in findings:
        print(name, description)
    raise SystemExit(0 if all(ok for _, _, ok in findings) else 1)
