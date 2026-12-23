"""CER and WER with the original and the degraded images.
  python evaluate_model.py --data data/val.jsonl             (validation)
  python evaluate_model.py --data PATH/test_paragraphs.json  (test)
"""
import argparse
import json
from pathlib import Path
from data_utils import LEVELS, degrade, load_data
from qwen import load_model, run_evaluation


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/val.jsonl")
    ap.add_argument("--lora")
    ap.add_argument("--output", default="eval_output")
    ap.add_argument("--levels", nargs="+", default=list(LEVELS), choices=list(LEVELS))
    a = ap.parse_args()
    data = load_data(a.data)
    proc, model = load_model(a.lora)
    results = {}
    for level in a.levels:
        transform = None if level == "original" else (lambda img, i, lv=level: degrade(img, lv, i))
        results[level], preds = run_evaluation(proc, model, data, transform)
        folder = Path(a.output) / level
        folder.mkdir(parents=True, exist_ok=True)
        for m, p in zip(data, preds):
            (folder / f"{m['id']}.txt").write_text(p, "utf-8")
        print(level, results[level])
        (Path(a.output) / "metrics.json").write_text(json.dumps(results, indent=2), "utf-8")


if __name__ == "__main__":
    main()
