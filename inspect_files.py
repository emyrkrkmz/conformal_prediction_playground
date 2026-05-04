# inspect_files.py
import numpy as np

files = [
    "./cumbersome/autokeras/cp-results/cp-results/calib_probs.npy",
    "./cumbersome/autokeras/cp-results/cp-results/test_probs.npy",
    "./cumbersome/autokeras/cp-results/cp-results/y_test_labels.npy",
    "./cumbersome/DenseNet/val_predictions.npz",
    "./cumbersome/DenseNet/test_predictions.npz",
]

for f in files:
    print("\nFILE:", f)
    data = np.load(f, allow_pickle=True)

    if isinstance(data, np.lib.npyio.NpzFile):
        print("keys:", data.files)
        for k in data.files:
            print(k, data[k].shape)
    else:
        print("shape:", data.shape)