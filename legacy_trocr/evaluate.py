import os
import torch
from torch.utils.data import DataLoader
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from jiwer import cer, wer
from dataset import OCRDataset


def collate_fn(batch):
    pixel_values = torch.stack([item["pixel_values"] for item in batch])
    labels = torch.tensor([item["labels"] for item in batch])
    return {
        "pixel_values": pixel_values,
        "labels": labels
    }


def evaluate():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using compute device for evaluation: {device}")

    #model_name = "microsoft/trocr-base-printed"
    model_name = "./saved_trocr_model"
    print(f"Loading model for evaluation: {model_name}...")
    processor = TrOCRProcessor.from_pretrained(model_name)
    model = VisionEncoderDecoderModel.from_pretrained(model_name).to(device)

    model.config.decoder_start_token_id = processor.tokenizer.cls_token_id
    model.config.pad_token_id = processor.tokenizer.pad_token_id
    model.config.vocab_size = model.config.decoder.vocab_size

    val_dataset = OCRDataset(
        annotation_file="data/b-mod_lines/valid_fixed.txt",
        img_dir="data/b-mod_lines/lines",
        processor=processor,
        max_samples=50
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0
    )

    model.eval()
    predictions = []
    references = []
    total_val_loss = 0.0

    print("\n" + "=" * 50)
    print("STARTING MODEL EVALUATION (CER & WER)")
    print("=" * 50)

    with torch.no_grad():
        for step, batch in enumerate(val_loader):
            pixel_values = batch["pixel_values"].to(device)
            labels_tensor = batch["labels"].to(device)

            # 1. Calculates Loss in Validation
            outputs = model(pixel_values=pixel_values, labels=labels_tensor)
            total_val_loss += outputs.loss.item()

            # 2. Generates predicted text
            generated_ids = model.generate(
                pixel_values,
                decoder_start_token_id=model.config.decoder_start_token_id,
                eos_token_id=processor.tokenizer.eos_token_id,  # End of sequency token
                pad_token_id=processor.tokenizer.pad_token_id,
                max_new_tokens=64,
                early_stopping=True,     # Stops generation at EOS
                no_repeat_ngram_size=3,  # Penalization for repeating 3 words
            )
            pred_text = processor.batch_decode(
                generated_ids, skip_special_tokens=True
            )[0]

            # 3. Reconstructs reference text (Ground Truth)
            labels = batch["labels"][0]
            clean_labels = [
                l.item() if isinstance(l, torch.Tensor) else l for l in labels
            ]
            clean_labels = [
                l if l != -100 else processor.tokenizer.pad_token_id
                for l in clean_labels
            ]
            ref_text = processor.tokenizer.decode(
                clean_labels, skip_special_tokens=True
            )

            predictions.append(pred_text.strip())
            references.append(ref_text.strip())

            if step < 50:
                print(f"\n--- Sample [{step+1}] ---")
                print(f"Reference  (GT)  : '{ref_text}'")
                print(f"Prediction (Pred): '{pred_text}'")

    avg_val_loss = total_val_loss / max(1, len(val_loader))

    valid_preds = []
    valid_refs = []
    for p, r in zip(predictions, references):
        if len(r) > 0:
            valid_preds.append(p)
            valid_refs.append(r)

    if len(valid_refs) > 0:
        character_error_rate = cer(valid_refs, valid_preds)
        word_error_rate = wer(valid_refs, valid_preds)
    else:
        character_error_rate = 1.0
        word_error_rate = 1.0

    print("\n" + "=" * 50)
    print("EVALUATION RESULTS")
    print("=" * 50)
    print(f"Validation Loss           : {avg_val_loss:.4f}")
    print(f"Character Error Rate (CER): {character_error_rate * 100:.2f}%")
    print(f"Word Error Rate (WER)     : {word_error_rate * 100:.2f}%")
    print("=" * 50 + "\n")


if __name__ == "__main__":
    evaluate()
