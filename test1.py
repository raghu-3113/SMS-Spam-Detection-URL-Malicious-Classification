"""Interactive URL classification or an offline external benchmark."""

import argparse
from pathlib import Path

from Spamapp.benchmark import BENCHMARK, benchmark_rows, file_digest, prepare_benchmark
from Spamapp.inference import ModelUnavailable, classify_url


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--prepare", type=Path, metavar="UCI_CSV")
    action.add_argument("--evaluate", action="store_true")
    action.add_argument("--check", action="store_true")
    parser.add_argument("--output", type=Path, default=BENCHMARK)
    args = parser.parse_args()
    if args.prepare:
        prepare_benchmark(args.prepare, args.output)
        print("SHA-256", file_digest(args.output))
    elif args.check:
        features, labels = benchmark_rows()
        print("URL evaluation rows:", len(labels), "features:", len(features[0]))
        print("Legitimate:", labels.count(0), "phishing:", labels.count(1))
    elif args.evaluate:
        from Spamapp.evaluation import evaluate_url

        print(evaluate_url())
    else:
        while True:
            try:
                print(classify_url(input("Enter URL: ").strip()))
            except ValueError as exc:
                print(exc)
            except (KeyboardInterrupt, EOFError):
                break


if __name__ == "__main__":
    try:
        main()
    except (ModelUnavailable, OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from None
