# convert_densenet.py

import numpy as np

val_data = np.load("./cumbersome/DenseNet/val_predictions.npz")
test_data = np.load("./cumbersome/DenseNet/test_predictions.npz")

val_probs = val_data["probs"]
val_labels = val_data["labels"]

test_probs = test_data["probs"]
test_labels = test_data["labels"]

np.savez(
    "./outputs/densenet_tissuemnist_outputs.npz",
    val_probs=val_probs,
    val_labels=val_labels,
    test_probs=test_probs,
    test_labels=test_labels,
)

print("Saved DenseNet")
print(val_probs.shape, test_probs.shape)