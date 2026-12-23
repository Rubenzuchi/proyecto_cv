"""Before training: shows 3 examples of each group."""
from PIL import Image
from data_utils import load_data

for group in ("train", "val"):
    data = load_data(f"data/{group}.jsonl")
    print(f"\n{group}: {len(data)} paragraphs")
    for i, d in enumerate(data[:3]):
        Image.open(d["image"]).convert("RGB").save(f"sample_{group}_{i}.png")
        print(f"--- sample_{group}_{i}.png\n{d['text']}")
