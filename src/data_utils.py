"""Reading of images, PAGE XML files and the test manifest. Does not need a GPU."""
import hashlib
import json
import re
import unicodedata
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

# Image-quality levels: (blur, contrast, noise)
LEVELS = {"original": (0, 1.0, 0), "easy": (0.6, 0.85, 5),
          "medium": (1.2, 0.65, 12), "hard": (2.0, 0.45, 22)}


def page_id(name):
    """Brno_HWR-10163_r004 -> 10163"""
    s = Path(name).stem.replace("Brno_HWR-", "")
    return re.sub(r"([_-][rl]\d+)+$", "", s)


def clean_text(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


def regions(xml):
    """Yields (id, points, text, (width, height)). The text in the XML is the ground truth."""
    root = ET.parse(xml).getroot()
    ns = {"p": root.tag.split("}")[0].strip("{")}
    page = root.find("p:Page", ns)
    size = (float(page.get("imageWidth")), float(page.get("imageHeight")))
    for region in page.findall(".//p:TextRegion", ns):
        points, lines = [], []
        for line in region.findall("p:TextLine", ns):  # line by line, so no text is repeated
            lines.append(clean_text(line.findtext("p:TextEquiv/p:Unicode", "", ns)))
            points += [tuple(map(float, p.split(",")))
                       for p in line.find("p:Coords", ns).get("points").split()]
        if points:
            yield region.get("id"), points, "\n".join(lines), size


def text_of(xml):
    return "\n".join(t for _, _, t, _ in regions(xml))


def is_valid(text):
    return all(text.split("\n")) and "\ufffd" not in text


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_data(path, limit=None):
    """Reads data/*.jsonl or the manifest test_paragraphs.json: [{id, image, text}]."""
    path = Path(path)
    if path.suffix == ".json":
        samples = json.loads(path.read_text("utf-8"))["samples"]
        data = [{"id": s["id"], "image": str(path.parent / s["image"]),
                 "text": text_of(path.parent / s["gt"])} for s in samples]
    else:
        data = [json.loads(l) for l in path.read_text("utf-8").splitlines()]
    return data[:limit] if limit else data


def degrade(img, level, seed):
    blur, contrast, noise = LEVELS[level]
    img = img.filter(ImageFilter.GaussianBlur(blur))
    img = ImageEnhance.Contrast(img).enhance(contrast)
    a = np.asarray(img, dtype=np.float32)
    a = a + np.random.default_rng(seed).normal(0, noise, a.shape)
    return Image.fromarray(a.clip(0, 255).astype(np.uint8))
