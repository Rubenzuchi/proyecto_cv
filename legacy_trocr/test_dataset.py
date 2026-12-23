import torch
from torch.utils.data import DataLoader
from transformers import TrOCRProcessor
from dataset import OCRDataset

# 1. Loads TrOCR's processor
processor = TrOCRProcessor.from_pretrained('microsoft/trocr-base-printed')

# 2. Relative files' routes
ANNOTATION_FILE = 'data/b-mod_lines/train.easy'
IMG_DIR = 'data/b-mod_lines/lines'

# 3. Creates new object of Dataset and DataLoader
train_dataset = OCRDataset(
    annotation_file=ANNOTATION_FILE,
    img_dir=IMG_DIR,
    processor=processor
)

train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)

# 4. Tests the first batch
batch = next(iter(train_loader))

# Convertimos el lote de etiquetas usando torch.stack o as_tensor
if isinstance(batch['labels'], list):
    labels_tensor = torch.stack([torch.as_tensor(l) for l in batch['labels']])
else:
    labels_tensor = batch['labels']

print("\n" + "="*50)
print("¡SUCCESSFUL VERIFICATION OF THE DATALOADER!")
print(f"Total number of loaded samples: {len(train_dataset)}")
print(f"Tensor's image format (batch): {batch['pixel_values'].shape}")
print(f"Tensor's label format (labels): {labels_tensor.shape}")
print("="*50 + "\n")
