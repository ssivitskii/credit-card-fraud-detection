"""Command-line interface: `python -m fraud_detection {download,train,predict}`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from . import data as d
from . import model as m


def cmd_download(args: argparse.Namespace) -> int:
    print(f"Downloading {d.DATA_URL} ...")
    path = d.download()
    print(f"Dataset saved to {path} (MD5 verified)")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    try:
        result = m.train()
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    m.save(result, args.model_path)

    for name, (rows, frauds) in result.split_sizes.items():
        print(f"{name:<10} {rows:>7} transactions, {frauds:>3} frauds")
    print("\nValidation average precision (PR AUC):")
    for name, ap in result.val_ap.items():
        print(f"  {name:<20} {ap:.3f}")
    low, high = result.val_gain_ci
    print(f"  boosting gain over baseline, 95% CI: [{low:+.3f}, {high:+.3f}]")
    print(f"Chosen model: {result.model_name}, threshold {result.threshold:.6g} (best F1 on validation)\n")

    low, high = result.test_ap_ci
    print(f"Test average precision: {result.test_ap:.3f} (95% CI {low:.3f}-{high:.3f})")
    print(f"Test ROC AUC: {result.test_roc_auc:.3f}")
    print(
        f"Test precision {result.test_precision:.3f}, recall {result.test_recall:.3f}, "
        f"F1 {result.test_f1:.3f} at threshold {result.threshold:.6g}"
    )
    print("Confusion matrix (rows = true, columns = predicted; legit, fraud):")
    print(result.test_confusion)
    print(f"\nModel saved to {args.model_path}")
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    try:
        bundle = m.load(args.model_path)
        transactions = pd.read_csv(args.input)
        scores = m.score(bundle, transactions)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    scores.to_csv(args.output if args.output else sys.stdout, index_label="row", float_format="%.6f")
    print(f"{scores['is_fraud'].sum()} of {len(scores)} transactions flagged as fraud", file=sys.stderr)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="fraud_detection", description="Credit card fraud detection")
    parser.add_argument("--model-path", type=Path, default=m.DEFAULT_MODEL_PATH, help="where the model is stored")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("download", help="download the dataset to data/creditcard.csv").set_defaults(func=cmd_download)
    sub.add_parser("train", help="train, choose and evaluate the model").set_defaults(func=cmd_train)

    p = sub.add_parser("predict", help="score transactions from a CSV file with columns V1..V28 and Amount")
    p.add_argument("input", type=Path, help="CSV file with transactions")
    p.add_argument("-o", "--output", type=Path, help="write scores here instead of stdout")
    p.set_defaults(func=cmd_predict)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
