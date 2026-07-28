"""Command-line interface (CLI) for Bilevel MILP DNN framework."""

import argparse
import numpy as np
import pandas as pd

from .sampling import sample_gapsplit, sample_gap_fba
from .models import BilevelTrainer


def main():
    parser = argparse.ArgumentParser(
        description="Bilevel MILP DNN CLI - Sampling, Training, Visualization"
    )
    subparsers = parser.add_subparsers(
        dest="command", help="Subcommand to execute"
    )

    # Subcommand: sample
    sample_parser = subparsers.add_parser(
        "sample", help="Sample metabolic model solution space"
    )
    sample_parser.add_argument(
        "--model", type=str, required=True, help="Path to LP/MPS model file"
    )
    sample_parser.add_argument(
        "--n-points", type=int, default=1000, help="Number of points to sample"
    )
    sample_parser.add_argument(
        "--n-secondary",
        type=int,
        default=3,
        help="Number of secondary variables",
    )
    sample_parser.add_argument(
        "--output-prefix",
        type=str,
        default="sample_out",
        help="Output file prefix",
    )
    sample_parser.add_argument(
        "--method",
        choices=["gapsplit", "fba"],
        default="gapsplit",
        help="Sampling method",
    )

    # Subcommand: train
    train_parser = subparsers.add_parser(
        "train", help="Train DNN on sampled points"
    )
    train_parser.add_argument(
        "--sample-csv",
        type=str,
        required=True,
        help="Path to continuous sample CSV",
    )
    train_parser.add_argument(
        "--model-path",
        type=str,
        required=True,
        help="Path to LP model for FBA evaluation",
    )
    train_parser.add_argument(
        "--n-train", type=int, default=1000, help="Number of training samples"
    )
    train_parser.add_argument(
        "--epochs", type=int, default=50, help="Training epochs"
    )
    train_parser.add_argument(
        "--runs", type=int, default=10, help="Number of experiment runs"
    )
    train_parser.add_argument(
        "--batch-size", type=int, default=32, help="DataLoader batch size"
    )
    train_parser.add_argument(
        "--lr", type=float, default=0.001, help="Learning rate"
    )
    train_parser.add_argument(
        "--red-factor", type=int, default=2, help="Layer reduction factor"
    )
    train_parser.add_argument(
        "--output-prefix",
        type=str,
        default="results_",
        help="Results output prefix",
    )

    args = parser.parse_args()

    if args.command == "sample":
        print(
            f"Sampling model '{args.model}' using {args.method} method "
            f"({args.n_points} points)..."
        )
        if args.method == "gapsplit":
            exc_df, int_df = sample_gapsplit(
                args.model,
                n_points=args.n_points,
                n_secondary=args.n_secondary,
            )
            exc_path = f"{args.output_prefix}_exch.csv"
            int_path = f"{args.output_prefix}_int.csv"
            exc_df.to_csv(exc_path, index=False)
            int_df.to_csv(int_path, index=False)
            print(
                f"Saved continuous samples to '{exc_path}' and integer "
                f"samples to '{int_path}'."
            )
        else:
            ex_in, int_in, objs = sample_gap_fba(args.model)
            np.savetxt(
                f"{args.output_prefix}_ex_inputs.csv", ex_in, delimiter=","
            )
            np.savetxt(
                f"{args.output_prefix}_int_inputs.csv", int_in, delimiter=","
            )
            np.savetxt(f"{args.output_prefix}_objs.csv", objs, delimiter=",")
            print(
                "Saved FBA perturbation samples with prefix "
                f"'{args.output_prefix}'."
            )

    elif args.command == "train":
        print(f"Loading samples from '{args.sample_csv}'...")
        samples_df = pd.read_csv(args.sample_csv)
        print(f"Sampling FBA ground truth from '{args.model_path}'...")
        inputs, int_inputs, objs = sample_gap_fba(args.model_path)

        trainer = BilevelTrainer(learning_rate=args.lr)
        print("Executing training runs...")
        results = trainer.run_experiment(
            samples_df=samples_df,
            inputs=inputs,
            objs=objs,
            n_train=args.n_train,
            runs=args.runs,
            epochs=args.epochs,
            batch_size=args.batch_size,
            red_factor=args.red_factor,
            save_prefix=args.output_prefix,
        )
        acc = results["accuracy"] * 100
        print(f"Training completed. Prediction Accuracy: {acc:.2f}%")

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
