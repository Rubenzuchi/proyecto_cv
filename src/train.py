"""LoRA fine-tuning of Qwen."""
import argparse
import csv
import math
import random
from pathlib import Path
import torch
from peft import LoraConfig, get_peft_model
from PIL import Image
from tqdm import tqdm
from data_utils import degrade, load_data
from qwen import DEVICE, build_prompt, fit_size, load_model, make_inputs, run_evaluation


def build_example(proc, sample, augment):
    img = Image.open(sample["image"]).convert("RGB")
    if augment and random.random() < 0.5:  # sometimes the image is made worse on purpose
        img = degrade(img, random.choice(["easy", "medium"]), random.randrange(10**6))
    img = fit_size(img)
    prompt = build_prompt(proc)
    x = make_inputs(proc, prompt + sample["text"] + proc.tokenizer.eos_token, img)
    n = make_inputs(proc, prompt, img)["input_ids"].shape[1]
    return x, n


def answer_loss(model, x, n):
    """Loss only on the answer: positions n-1 ... L-2 predict the tokens n ... L-1."""
    ids = x["input_ids"]
    k = ids.shape[1] - n + 1
    try:
        logits = model(**x, logits_to_keep=k, use_cache=False).logits[:, -k:-1]
    except TypeError:  # in case this model does not support logits_to_keep
        logits = model(**x, use_cache=False).logits[:, n - 1:-1]
    logits = logits.float()
    return torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.size(-1)), ids[:, n:].reshape(-1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="lora_qwen")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--accumulate", type=int, default=8)
    ap.add_argument("--max-train", type=int, default=3000)
    ap.add_argument("--max-val", type=int, default=100)
    ap.add_argument("--no-amp", action="store_true", help="use it if the loss is nan")
    ap.add_argument("--no-augmentation", action="store_true")
    a = ap.parse_args()
    random.seed(42)
    torch.manual_seed(42)

    train = load_data("data/train.jsonl")
    random.shuffle(train)
    train = train[: a.max_train]
    val = load_data("data/val.jsonl", a.max_val)
    if not train or not val:
        raise SystemExit("data/train.jsonl or data/val.jsonl is empty")

    proc, model = load_model()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank,
                                             lora_dropout=0.05, target_modules="all-linear"))
    model.print_trainable_parameters()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr)
    amp = DEVICE == "cuda" and not a.no_amp
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    before, _ = run_evaluation(proc, model, val)
    print("BEFORE:", before)
    torch.cuda.empty_cache()
    best = math.inf
    for epoch in range(1, a.epochs + 1):
        model.train()
        random.shuffle(train)
        bar = tqdm(train, desc=f"epoch {epoch}")
        for i, m in enumerate(bar, 1):
            with torch.autocast(DEVICE, enabled=amp):
                loss = answer_loss(model, *build_example(proc, m, not a.no_augmentation))
            if not torch.isfinite(loss):
                raise SystemExit("The loss is not a number: repeat with --no-amp")
            scaler.scale(loss / a.accumulate).backward()
            bar.set_postfix(loss=f"{loss.item():.3f}")
            if i % a.accumulate == 0 or i == len(train):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad()
        model.save_pretrained(a.output + "_last")  # backup copy
        r, _ = run_evaluation(proc, model, val)
        print(f"Epoch {epoch}:", r)
        if r["capped_cer"] < best:
            best = r["capped_cer"]
            model.save_pretrained(a.output)
    log_file = Path("experiments.csv")
    is_new = not log_file.exists()
    with log_file.open("a", newline="") as f:
        w = csv.writer(f)
        if is_new:
            w.writerow(["model", "lr", "rank", "augmentation", "epochs", "max_train",
                        "capped_cer_before", "best_capped_cer"])
        w.writerow([a.output, a.lr, a.rank, not a.no_augmentation, a.epochs, len(train),
                    round(before["capped_cer"], 2), round(best, 2)])
    print(f"Best model in {a.output}: capped CER {best:.2f}% (before {before['capped_cer']:.2f}%)")


if __name__ == "__main__":
    main()
