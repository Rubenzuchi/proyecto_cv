import os
import gc
import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from dataset import OCRDataset

# Returns a dictionary with unified images and texts
def collate_fn(batch):
    # Stacks every individual image tensor into one
    pixel_values = torch.stack([item["pixel_values"] for item in batch])
    # Converts labels into a tensor 
    labels = torch.tensor([item["labels"] for item in batch])
    return {
        "pixel_values": pixel_values,
        "labels": labels
    }

def train():
    # Decides whether to use GPU or CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using compute device: {device}")

    # Loads or downloads from cache the pretrained model and sends it to local memory
    model_name = 'microsoft/trocr-base-printed'
    print(f"Loading base model and processor: {model_name}...")
    processor = TrOCRProcessor.from_pretrained(model_name)
    model = VisionEncoderDecoderModel.from_pretrained(model_name).to(device)

    # 1. FREEZE ENCODER WEIGHTS TO SAVE CPU RAM
    # This prevents storing heavy gradient graphs for the encoder
    for param in model.encoder.parameters():
        param.requires_grad = False

    # ID to start generating text
    model.config.decoder_start_token_id = processor.tokenizer.cls_token_id
    # ID that represents padding
    model.config.pad_token_id = processor.tokenizer.pad_token_id
    # ID for EOS
    model.config.eos_token_id = processor.tokenizer.eos_token_id
    # Vocabulary size
    model.config.vocab_size = model.config.decoder.vocab_size

    # Load dataset
    train_dataset = OCRDataset(
        annotation_file='data/b-mod_lines/train_all_fixed.txt',
        img_dir='data/b-mod_lines/lines',
        processor=processor,
        max_samples=30000
    )

    # Process images one by one
    train_loader = DataLoader(
        train_dataset, 
        batch_size=24, 
        shuffle=True, 
        collate_fn=collate_fn,
        num_workers=0
    )

    # Only optimize trainable parameters (Decoder only)
    optimizer = AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=5e-5)
    epochs = 3

    print("\n" + "="*50)
    print("STARTING TROCR FINE-TUNING PROCESS")
    print("="*50)

    # Activates training mode
    model.train()
    for epoch in range(epochs):
        train_loss = 0.0

        for step, batch in enumerate(train_loader):
            pixel_values = batch["pixel_values"].to(device)
            labels = batch["labels"].to(device)

            # Cleans calculated gradients from previous step
            optimizer.zero_grad()

            # Process the image and compare the prediction with the label
            outputs = model(pixel_values=pixel_values, labels=labels)
            # Calculates loss
            loss = outputs.loss
 
            loss.backward()
            # Optimizer adjusts the decodifier weights to reduce loss
            optimizer.step()

            train_loss += loss.item()

            print(f"Epoch [{epoch+1}/{epochs}] | Step [{step+1}/{len(train_loader)}] | Loss: {loss.item():.4f}")

            # Free memory explicitly after each step
            del outputs, loss, pixel_values, labels
            gc.collect()

        # Calculates avg loss
        avg_train_loss = train_loss / len(train_loader)
        print(f"\n---> EPOCH {epoch+1} SUMMARY: Average Loss = {avg_train_loss:.4f}\n")

        epoch_output_dir = f"./saved_trocr_epoch_{epoch+1}"
        os.makedirs(epoch_output_dir, exist_ok=True)
        model.save_pretrained(epoch_output_dir)
        processor.save_pretrained(epoch_output_dir)
        print(f"Epoch's checkpoint {epoch+1} saved in {epoch_output_dir}\n")

    output_dir = "./saved_trocr_model"
    os.makedirs(output_dir, exist_ok=True)
    print(f"Saving fine-tuned model and processor to {output_dir}...")
    model.save_pretrained(output_dir)
    processor.save_pretrained(output_dir)
    print("Model saved successfully!")

if __name__ == "__main__":
    train()
