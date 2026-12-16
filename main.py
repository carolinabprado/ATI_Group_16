"""
Command-line entry point.

    python main.py train --task classification
    python main.py train --task regression
    python main.py predict
    python main.py client --input new_purchase.json
    python main.py dashboard
"""
import argparse

import yaml


def load_config(path: str = "config.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(description="ETAI 2026/27 group project pipeline")
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train", help="raw data -> saved model")
    train.add_argument("--task", choices=["classification", "regression"], required=True)

    sub.add_parser("predict", help="batch predictions for test.csv (uses saved models)")

    client = sub.add_parser("client", help="predictions for one new purchase")
    client.add_argument("--input", required=True, help="JSON file with one purchase")

    sub.add_parser("dashboard", help="predictions + LIME -> outputs/dashboard/dashboard.html (needs both trained models)")

    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    config = load_config(args.config)

    if args.command == "train" and args.task == "classification":
        from src.train_classification import train_classification
        train_classification(config)
        return

    if args.command == "train" and args.task == "regression":
        from src.train_regression import train_regression
        train_regression(config)
        return

    if args.command == "predict":
        from src.predict import predict_batch
        predict_batch(config)
        return

    if args.command == "client":
        from src.predict import predict_client
        predict_client(args.input, config)
        return

    if args.command == "dashboard":
        from src.dashboard import build_dashboard
        from src.dashboard_export import export_explanations, export_predictions
        table, extra = export_predictions(config)
        export_explanations(table, extra, config)
        d = config["dashboard"]
        build_dashboard(d["predictions"], d["explanations"], d["html"], config["classification"]["threshold"])
        return

    # TODO: call the functions in src/ for the other commands
    raise NotImplementedError(f"'{args.command}' not implemented yet")


if __name__ == "__main__":
    main()


