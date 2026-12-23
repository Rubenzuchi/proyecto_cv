"""Launches several trainings, changing only one thing each time."""
import subprocess
import sys

EXPERIMENTS = {
    "base": [],
    "low_lr": ["--lr", "5e-5"],
    "rank_16": ["--rank", "16"],
    "no_augmentation": ["--no-augmentation"],
}
for name, options in EXPERIMENTS.items():
    subprocess.run([sys.executable, "train.py", "--output", f"models/{name}", *options], check=True)
print(open("experiments.csv").read())
