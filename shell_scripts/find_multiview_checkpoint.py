"""Find one completed W&B multiview run for a Slurm array seed."""
import sys
from pathlib import Path

import yaml


def find_checkpoint(root, seed):
    """
    用例：
    python shell_scripts/find_multiview_checkpoint.py \
    wandb/ENRC/gtsrb/run-ENRCgtsrb-multiview/wandb 1

    查找 GTSRB 的 seed 1 模型
    """
    matches = []
    for model in root.glob("run-*/files/save_dict.pt"):
        config = model.with_name("config.yaml")
        if not config.is_file():
            continue
        with config.open(encoding="utf-8") as stream:
            args = yaml.safe_load(stream) or {}
        if (args.get("seed", {}).get("value") == seed
                and args.get("multiview_enabled", {}).get("value") is True):
            matches.append(model)
    if len(matches) != 1:
        raise SystemExit(
            f"Found {len(matches)} multiview checkpoints for seed {seed} in {root}. "
            "Pass explicit model paths to the evaluation script."
        )
    return matches[0]


if __name__ == "__main__":
    print(find_checkpoint(Path(sys.argv[1]), int(sys.argv[2])))
