import os
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score

from cp import run_class_conditional_conformal

OUTPUT_DIR = "./outputs"

MODELS = [
    ("ResNet-50 @ 28", "Sedef", "resnet50_28_tissuemnist"),
    ("ResNet-50 @ 224", "Rabia", "resnet50_224_tissuemnist"),
    ("ViT-B/16 M2", "Zeynep", "vit_model2_tissuemnist"),
    ("ViT-B/16 M1", "Zeynep", "vit_model1_tissuemnist"),
    # ("AutoSklearn / AutoKeras", "Bahadır", "autokeras_tissuemnist"),
    ("ResNet-18 @ 28", "Emir", "resnet18_28_tissuemnist_scratch"),
    ("ResNet-18 @ 224", "Emir", "resnet18_224_tissuemnist_scratch"),
    ("DenseNet", "Nusret", "densenet_tissuemnist"),
]

ALPHA = 0.05  # 95% confidence

rows = []

for display_name, owner, file_name in MODELS:
    path = os.path.join(OUTPUT_DIR, f"{file_name}_outputs.npz")

    if not os.path.exists(path):
        rows.append({
            "Model": display_name,
            "By": owner,
            "Accuracy": "(missing)",
            "Macro AUC": "(missing)",
            "Coverage": "(missing)",
            "Set Size": "(missing)",
        })
        continue

    data = np.load(path)

    val_probs = data["val_probs"]
    val_labels = data["val_labels"].reshape(-1)
    test_probs = data["test_probs"]
    test_labels = data["test_labels"].reshape(-1)

    preds = np.argmax(test_probs, axis=1)

    acc = accuracy_score(test_labels, preds)

    try:
        y_true_onehot = np.eye(test_probs.shape[1])[test_labels]
        auc = roc_auc_score(
            y_true_onehot,
            test_probs,
            multi_class="ovr",
            average="macro",
        )
    except Exception:
        auc = np.nan

    cp_result = run_class_conditional_conformal(
        cal_probs=val_probs,
        cal_labels=val_labels,
        test_probs=test_probs,
        test_labels=test_labels,
        alpha=ALPHA,
    )

    metrics = cp_result["metrics"]

    rows.append({
        "Model": display_name,
        "By": owner,
        "Accuracy": f"{acc * 100:.2f}%",
        "Macro AUC": f"{auc:.4f}" if not np.isnan(auc) else "N/A",
        "Coverage": f"{metrics['coverage'] * 100:.2f}%",
        "Set Size": f"{metrics['avg_set_size']:.2f}",
    })

df = pd.DataFrame(rows)

print(df.to_string(index=False))

df.to_csv("model_summary_table.csv", index=False)
print("\nSaved: model_summary_table.csv")