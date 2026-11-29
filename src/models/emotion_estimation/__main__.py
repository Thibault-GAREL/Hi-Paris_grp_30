"""Run the final emotion estimation model."""

import argparse
from pathlib import Path

from .config import EmotionEstimationConfig
from .model import fit
from .pipeline import predict


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fit", "predict", "all"))
    parser.add_argument("--mode", choices=("DEBUG", "FULL"), default="DEBUG")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    overrides = {"mode": args.mode}
    if args.output_dir is not None:
        overrides["output_dir"] = args.output_dir
    config = EmotionEstimationConfig(**overrides)
    if args.action in ("fit", "all"):
        fit(config)
    if args.action in ("predict", "all"):
        predict(config)


if __name__ == "__main__":
    main()
