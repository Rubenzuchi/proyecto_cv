"""A single paragraph: python transcribe_one.py image.jpg paragraph.xml [lora_path]"""
import sys
from PIL import Image
from data_utils import text_of
from qwen import compute_metrics, load_model, transcribe

proc, model = load_model(sys.argv[3] if len(sys.argv) > 3 else None)
reference = text_of(sys.argv[2])
prediction = transcribe(proc, model, Image.open(sys.argv[1]).convert("RGB"))
print(f"--- Ground truth (XML):\n{reference}\n--- Qwen:\n{prediction}\n{compute_metrics([reference], [prediction])}")
