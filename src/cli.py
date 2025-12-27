import argparse
import yaml
from pathlib import Path

from src.training.train import train_model
from src.training.evaluate import evaluate_model
from src.utils.seed import set_seed


def load_config(config_path: str) -> dict:
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    return config


def parse_args():
    parser = argparse.ArgumentParser(
        description="Multimodal Clinical Outcome Prediction CLI"
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # -------------------------
    # Train command
    # -------------------------
    train_parser = subparsers.add_parser(
        "train", help="Train a model using the specified config file"
    )
    train_parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to YAML configuration file",
    )

    # -------------------------
    # Evaluate command
    # -------------------------
    eval_parser = subparsers.add_parser(
        "evaluate", help="Evaluate a trained model using the specified config file"
    )
    eval_parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to YAML configuration file",
    )

    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)

    seed = config.get("reproducibility", {}).get("seed", 42)
    set_seed(seed)

    if args.command == "train":
        train_model(config)

    elif args.command == "evaluate":
        evaluate_model(config)

    else:
        raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    main()
