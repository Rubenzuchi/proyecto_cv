"""Checks that the paragraph test set is the same as the one of the benchmark.
python check_testset.py PATH/test_paragraphs.json
"""
import json
import sys
from pathlib import Path
from data_utils import sha256, text_of

manifest = Path(sys.argv[1])
samples = json.loads(manifest.read_text("utf-8"))["samples"]
ok, bad = 0, []
for s in samples:
    img, gt = manifest.parent / s["image"], manifest.parent / s["gt"]
    if (img.exists() and gt.exists() and sha256(img) == s["image_sha256"]
            and sha256(gt) == s["gt_sha256"] and text_of(gt)):
        ok += 1
    else:
        bad.append(s["id"])
print(f"Correct: {ok}/{len(samples)}")
if bad:
    print("Missing or changed:", len(bad), bad[:5])
