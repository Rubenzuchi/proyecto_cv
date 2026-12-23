"""Load Qwen, transcribe an image and measure the errors."""
import re
import statistics
import torch
from jiwer import process_characters, wer
from PIL import Image
from tqdm import tqdm
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL_NAME = "Qwen/Qwen3.5-0.8B"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
INSTRUCTION = "Transcribe the handwritten Czech text in the image. Keep the line breaks. Output only the text."


def load_model(lora=None):
    proc = AutoProcessor.from_pretrained(MODEL_NAME)
    model = AutoModelForImageTextToText.from_pretrained(MODEL_NAME, dtype=torch.float32).to(DEVICE)
    if lora:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, lora)
    return proc, model


def fit_size(img, min_side=768, max_side=1280):
    """Enlarges small images and shrinks large ones."""
    side = max(img.size)
    f = min(max(side, min_side), max_side) / side
    return img.resize((max(32, round(img.width * f)), max(32, round(img.height * f))), Image.BICUBIC)


def build_prompt(proc):
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": INSTRUCTION}]}]
    return proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                    enable_thinking=False)


def make_inputs(proc, text, img):
    return proc(text=[text], images=[img], return_tensors="pt").to(DEVICE)


@torch.no_grad()
def transcribe(proc, model, img):
    model.eval()
    x = make_inputs(proc, build_prompt(proc), fit_size(img))
    with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
        out = model.generate(**x, max_new_tokens=1000, do_sample=False, repetition_penalty=1.05)
    t = proc.decode(out[0][x["input_ids"].shape[1]:], skip_special_tokens=True)
    return re.sub(r"<think>.*?</think>", "", t, flags=re.S).strip()


def compute_metrics(refs, preds):
    """CER, capped CER, median CER and WER in %. Line breaks count as spaces."""
    refs = [" ".join(r.split()) for r in refs]
    preds = [" ".join(p.split()) for p in preds]
    errors = []
    for r, p in zip(refs, preds):
        m = process_characters(r, p)
        errors.append(m.substitutions + m.deletions + m.insertions)
    total = sum(map(len, refs))
    return {"cer": 100 * sum(errors) / total,
            "capped_cer": 100 * sum(min(e, len(r)) for e, r in zip(errors, refs)) / total,
            "median_cer": statistics.median(100 * e / len(r) for e, r in zip(errors, refs)),
            "wer": 100 * wer(refs, preds)}


def run_evaluation(proc, model, data, transform=None):
    preds = []
    for i, m in enumerate(tqdm(data, desc="evaluating")):
        img = Image.open(m["image"]).convert("RGB")
        preds.append(transcribe(proc, model, transform(img, i) if transform else img))
    return compute_metrics([m["text"] for m in data], preds), preds
