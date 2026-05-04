import os
import numpy as np

INPUT_DIR = "./cumbersome/autokeras/new-labels-for-cp"
OUTPUT_PATH = "./outputs/autokeras_tissuemnist_outputs.npz"

val_probs = np.load(os.path.join(INPUT_DIR, "calib_probs.npy"))
val_labels = np.load(os.path.join(INPUT_DIR, "y_calib_labels.npy")).reshape(-1)

test_probs = np.load(os.path.join(INPUT_DIR, "test_probs.npy"))
test_labels = np.load(os.path.join(INPUT_DIR, "y_test_labels.npy")).reshape(-1)

assert len(val_probs) == len(val_labels), f"val mismatch: {len(val_probs)} vs {len(val_labels)}"
assert len(test_probs) == len(test_labels), f"test mismatch: {len(test_probs)} vs {len(test_labels)}"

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