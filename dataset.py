import os
from PIL import Image
from torch.utils.data import Dataset

# Create a class that inherits from class Dataset (PyTorch)
class OCRDataset(Dataset):

    # Just execute one time when dataset is created
    def __init__(self, annotation_file, img_dir, processor, max_target_length=128, max_samples=None):
        self.img_dir = img_dir
        self.processor = processor
        self.max_target_length = max_target_length
        self.samples = []

        # Read the annotation file (i.e. train.easy)
        with open(annotation_file, 'r', encoding='utf-8') as f:
            for line_idx, line in enumerate(f):
                # Stop reading if we reached max_samples limit to protect CPU RAM
                if max_samples and line_idx >= max_samples:
                    break
                
                line = line.strip()
                if not line:
                    continue
                # Separate the image name and the actual transcription
                parts = line.split(' ', 1)
                if len(parts) == 2:
                    img_name, text = parts
                    self.samples.append((img_name, text))

        print(f"Dataset correctly loaded from '{annotation_file}': {len(self.samples)} found samples.")

    # Returns how many pictures are
    def __len__(self):
        return len(self.samples)

    # Is executed each time an image is asked by the neural network
    def __getitem__(self, idx):
        img_name, text = self.samples[idx]
        img_path = os.path.join(self.img_dir, img_name)

        # 1. Load the image
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            image = Image.new("RGB", (384, 384), (255, 255, 255))

        # 2. Preprocess the image for TrOCR (Resize/Normalization)
        pixel_values = self.processor(images=image, return_tensors="pt").pixel_values.squeeze(0)

        # 3. Tokenize the actual text for calculating the loss
        labels = self.processor.tokenizer(
            text, 
            padding="max_length", 
            max_length=self.max_target_length,
            truncation=True
        ).input_ids

        # Replace padding by -100 to not calculate loss over whitespace
        labels = [label if label != self.processor.tokenizer.pad_token_id else -100 for label in labels]

        return {
            "pixel_values": pixel_values,
            "labels": labels
        }