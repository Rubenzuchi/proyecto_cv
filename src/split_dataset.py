"""Splits the 161 paragraphs of the test set BY PAGE into train / val / heldout
(a page is never in two groups). Used because no separate training data was available.

  python split_dataset.py PATH/test_paragraphs.json

Creates data/train.jsonl, data/val.jsonl and data/heldout.jsonl, plus the lists of
paragraph ids data/train_ids.txt, data/val_ids.txt and data/heldout_ids.txt.
The final exam is done on heldout (the model never sees it). It is NOT the full official
test: this must be said in the report, and the model must also be measured BEFORE
training on heldout to compare before and after.
"""
import json
import random
import sys
from pathlib import Path
from data_utils import is_valid, load_data, page_id

data = [m for m in load_data(sys.argv[1]) if is_valid(m["text"])]
by_page = {}
for m in data:
    by_page.setdefault(page_id(m["id"]), []).append(m)
pages = sorted(by_page)
random.Random(42).shuffle(pages)
n_heldout, n_val = max(1, round(len(pages) * 0.25)), max(1, round(len(pages) * 0.08))
groups = {"heldout": pages[:n_heldout],
          "val": pages[n_heldout:n_heldout + n_val],
          "train": pages[n_heldout + n_val:]}
Path("data").mkdir(exist_ok=True)
for name, group_pages in groups.items():
    rows = [m for p in group_pages for m in by_page[p]]
    Path(f"data/{name}.jsonl").write_text(
        "".join(json.dumps(m, ensure_ascii=False) + "\n" for m in rows), "utf-8")
    Path(f"data/{name}_ids.txt").write_text("".join(m["id"] + "\n" for m in rows), "utf-8")
    print(f"{name}: {len(group_pages)} pages, {len(rows)} paragraphs")
