import os
import numpy as np
import medmnist
from medmnist import INFO

# 🔁 burayı değiştirerek model_1 / model_2 seçebilirsin
INPUT_DIR = "./cumbersome/ViT/model_2-20260503T182250Z-3-001/model_2"
OUTPUT_PATH = "./outputs/vit_model2_tissuemnist_outputs.npz"

# Load probs
val_probs = np.load(os.path.join(INPUT_DIR, "val_probabilities.npy"))
test_probs = np.load(os.path.join(INPUT_DIR, "test_probabilities.npy"))
test_labels = np.load(os.path.join(INPUT_DIR, "y_test_labels.npy"))

# Load val labels
info = INFO["tissuemnist"]
DataClass = getattr(medmnist, info["python_class"])

val_dataset = DataClass(split="val", download=True)
val_labels = val_dataset.labels.reshape(-1)

# Save
np.savez(
    OUTPUT_PATH,
    val_probs=val_probs,
    val_labels=val_labels,
    test_probs=test_probs,
    test_labels=test_labels,
)

print("Saved:", OUTPUT_PATH)
print(val_probs.shape, test_probs.shape)