import os
import numpy as np

INPUT_DIR = "./cumbersome/ResNet-50 @ 28/resnet50-28_results"
OUTPUT_DIR = "./outputs"
OUTPUT_PATH = os.path.join(OUTPUT_DIR, "resnet50_28_tissuemnist_outputs.npz")

os.makedirs(OUTPUT_DIR, exist_ok=True)

val_probs = np.load(os.path.join(INPUT_DIR, "val_probabilities.npy"))
val_labels = np.load(os.path.join(INPUT_DIR, "val_labels.npy")).reshape(-1)

test_probs = np.load(os.path.join(INPUT_DIR, "test_probabilities.npy"))
test_labels = np.load(os.path.join(INPUT_DIR, "test_labels.npy")).reshape(-1)

np.savez(
    OUTPUT_PATH,
    val_probs=val_probs,
    val_labels=val_labels,
    test_probs=test_probs,
    test_labels=test_labels,
)

print("Saved:", OUTPUT_PATH)
print("val_probs:", val_probs.shape)
print("val_labels:", val_labels.shape)
print("test_probs:", test_probs.shape)
print("test_labels:", test_labels.shape)