"""Offline SMS experiment. Importing this module never trains a model."""

import argparse
import csv
from pathlib import Path

from Spamapp.features import LANGUAGES, ROOT, read_messages, split_messages
from Spamapp.inference import ModelUnavailable, classify_sms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument(
        "--train",
        metavar="NEW_DIRECTORY",
        type=Path,
        help="Explicitly fit both SMS classifiers and write a holdout report",
    )
    action.add_argument("--samples", action="store_true", help="Predict the bundled examples")
    args = parser.parse_args()
    if args.train:
        from Spamapp.evaluation import train_sms

        print("SMS_MODEL_SHA256=" + train_sms(args.train))
    elif args.samples:
        with (ROOT / "Dataset" / "test_sms.csv").open(encoding="utf-8-sig", newline="") as f:
            for index, row in enumerate(csv.DictReader(f)):
                language = LANGUAGES[index % 2]
                print(index + 1, language, classify_sms(row["test_messages"], language))
    else:
        train, test = split_messages(read_messages())
        print("SMS training pairs:", len(train))
        print("SMS holdout pairs:", len(test))


if __name__ == "__main__":
    try:
        main()
    except (ModelUnavailable, OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from None
