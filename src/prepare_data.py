"""Creates data/train.jsonl and data/val.jsonl from OTHER data, without any test page.

  python prepare_data.py --test test_paragraphs.json --xml FOLDER
  python prepare_data.py --test test_paragraphs.json --list train.txt --images FOLDER
"""
import argparse
import json
import random
from pathlib import Path
from PIL import Image
from data_utils import clean_text, is_valid, page_id, regions


def from_xml(folder, test_pages, save):
    for xml in sorted(Path(folder).rglob("*.xml")):
        imgs = [xml.with_suffix(e) for e in (".jpg", ".jpeg", ".png") if xml.with_suffix(e).exists()]
        if page_id(xml.name) in test_pages or not imgs:
            continue
        img = Image.open(imgs[0]).convert("RGB")
        for rid, points, text, (width, height) in regions(xml):
            if not is_valid(text):
                continue
            # the XML may refer to another image size: the coordinates are scaled
            xs = [x * img.width / width for x, _ in points]
            ys = [y * img.height / height for _, y in points]
            box = (max(0, int(min(xs))), max(0, int(min(ys))),
                   min(img.width, int(max(xs)) + 1), min(img.height, int(max(ys)) + 1))
            save(page_id(xml.name), f"{xml.stem}_{rid}", img.crop(box), text)


def from_lines(list_file, folder, test_pages, save):
    """If there are only single lines, stacks 1 to 8 of the same page."""
    pages = {}
    for row in Path(list_file).read_text("utf-8").splitlines():
        p = row.strip().split(None, 1)
        if len(p) == 2 and page_id(p[0]) not in test_pages and "\ufffd" not in p[1]:
            if (Path(folder) / p[0]).exists():
                pages.setdefault(page_id(p[0]), []).append((p[0], clean_text(p[1])))
    for group, lines in pages.items():
        lines.sort()
        i = n = 0
        while i < len(lines):
            chunk = lines[i:i + random.randint(1, 8)]
            i, n = i + len(chunk), n + 1
            imgs = [Image.open(Path(folder) / f).convert("RGB") for f, _ in chunk]
            canvas = Image.new("RGB", (max(x.width for x in imgs) + 40,
                                       sum(x.height for x in imgs) + 40), "white")
            y = 20
            for x in imgs:
                canvas.paste(x, (20, y))
                y += x.height
            save(group, f"{group}_p{n}", canvas, "\n".join(t for _, t in chunk))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", required=True)
    ap.add_argument("--xml")
    ap.add_argument("--list")
    ap.add_argument("--images")
    a = ap.parse_args()
    if bool(a.xml) == bool(a.list) or (a.list and not a.images):
        ap.error("use --xml FOLDER, or --list FILE --images FOLDER")
    random.seed(42)
    test_pages = {page_id(s["id"]) for s in json.loads(Path(a.test).read_text("utf-8"))["samples"]}
    out = Path("data")
    (out / "img").mkdir(parents=True, exist_ok=True)
    groups = {}

    def save(group, name, img, text):
        path = out / "img" / f"{name}.png"
        img.save(path)
        groups.setdefault(group, []).append({"id": name, "image": str(path), "text": text})

    if a.xml:
        from_xml(a.xml, test_pages, save)
    else:
        from_lines(a.list, a.images, test_pages, save)
    pages = sorted(groups)
    if len(pages) < 2:
        raise SystemExit(f"At least 2 non-test pages are needed; found {len(pages)}.")
    random.shuffle(pages)
    n_val = max(1, len(pages) // 20)
    for name, chosen in (("val", pages[:n_val]), ("train", pages[n_val:])):
        rows = [m for g in chosen for m in groups[g]]
        random.shuffle(rows)
        (out / f"{name}.jsonl").write_text(
            "".join(json.dumps(m, ensure_ascii=False) + "\n" for m in rows), "utf-8")
        print(f"{name}: {len(chosen)} pages, {len(rows)} paragraphs")


if __name__ == "__main__":
    main()
