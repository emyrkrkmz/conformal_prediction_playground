import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models, transforms
import medmnist
from medmnist import INFO
from tqdm import tqdm

# =====================
# CONFIG
# =====================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DATA_FLAG = "tissuemnist"
BATCH_SIZE = 64   # GPU varsa 128 yapabilirsin
IMAGE_SIZE = 224

MODEL_PATH = "./cumbersome/ResNet-50 & 224/resnet50_224_1.pth"
OUTPUT_PATH = "./outputs/resnet50_224_tissuemnist_outputs.npz"

# =====================
# TRANSFORMS
# =====================
transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5]*3, std=[0.5]*3),
])

# =====================
# DATA
# =====================
info = INFO[DATA_FLAG]
DataClass = getattr(medmnist, info["python_class"])

val_dataset = DataClass(split="val", transform=transform, download=True)
test_dataset = DataClass(split="test", transform=transform, download=True)

val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# =====================
# MODEL
# =====================
model = models.resnet50(weights=None)
model.fc = nn.Linear(model.fc.in_features, 8)

state_dict = torch.load(MODEL_PATH, map_location=DEVICE)

# bazı checkpointlerde wrapper olur
if "net" in state_dict:
    state_dict = state_dict["net"]

if "model_state_dict" in state_dict:
    state_dict = state_dict["model_state_dict"]

model.load_state_dict(state_dict)

model = model.to(DEVICE)
model.eval()

# =====================
# INFERENCE FUNCTION
# =====================
def get_probs(loader):
    all_probs = []
    all_labels = []

    with torch.no_grad():
        for images, labels in tqdm(loader, desc="Inference"):
            images = images.to(DEVICE)
            labels = labels.view(-1).numpy()

            logits = model(images)
            probs = torch.softmax(logits, dim=1)

            all_probs.append(probs.cpu().numpy())
            all_labels.append(labels)

    return np.concatenate(all_probs), np.concatenate(all_labels)

# =====================
# RUN
# =====================
print("Running inference...")

val_probs, val_labels = get_probs(val_loader)
test_probs, test_labels = get_probs(test_loader)

# =====================
# SAVE
# =====================
os.makedirs("./outputs", exist_ok=True)

np.savez(
    OUTPUT_PATH,
    val_probs=val_probs,
    val_labels=val_labels,
    test_probs=test_probs,
    test_labels=test_labels,
)

print("\nSaved:", OUTPUT_PATH)
print("val_probs:", val_probs.shape)
print("test_probs:", test_probs.shape)