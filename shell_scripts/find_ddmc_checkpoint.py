"""Resolve a CIP evaluation task to an explicit checkpoint or a unique DDMC run."""
import argparse
from pathlib import Path

import yaml


def find_checkpoint(root, seed):
    matches = []
    for model in root.glob("run-*/files/save_dict.pt"):
        config = model.with_name("config.yaml")
        if not config.is_file():
            continue
        with config.open(encoding="utf-8") as stream:
            args = yaml.safe_load(stream) or {}
        if (args.get("seed", {}).get("value") == seed
                and args.get("ddmc_enabled", {}).get("value") is True):
            matches.append(model)

    if len(matches) != 1:
        raise SystemExit(
            f"Found {len(matches)} DDMC checkpoints for seed {seed} in {root}. "
            "Pass explicit model paths to the evaluation script."
        )
    return matches[0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("task_id", type=int)
    parser.add_argument("models", nargs="*", type=Path)
    args = parser.parse_args()
    if args.models:
        if not 0 <= args.task_id < len(args.models):
            parser.error(f"No model for array task {args.task_id}. Check --array.")
        model = args.models[args.task_id]
        if not model.is_file():
            parser.error(f"Missing checkpoint: {model}")
    else:
        model = find_checkpoint(args.root, args.task_id)
    print(model)
