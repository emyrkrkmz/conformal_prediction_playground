import os
import numpy as np
from cp import run_class_conditional_conformal

OUTPUT_DIR = "./outputs"

models = [
    "resnet18_28_tissuemnist_scratch",
    "resnet18_224_tissuemnist_scratch",
    "resnet50_28_tissuemnist",
    "resnet50_224_tissuemnist",
    # "autokeras_tissuemnist",
    "densenet_tissuemnist",
    "vit_model2_tissuemnist"
]


TISSUEMNIST_CLASSES = {
    0: "Collecting Duct, Connecting Tubule",
    1: "Distal Convoluted Tubule",
    2: "Glomerular endothelial cells",
    3: "Interstitial endothelial cells",
    4: "Leukocytes",
    5: "Podocytes",
    6: "Proximal Tubule Segments",
    7: "Thick Ascending Limb",
}

alphas = [0.1, 0.05]

results = []

for model_name in models:
    path = os.path.join(OUTPUT_DIR, f"{model_name}_outputs.npz")
    data = np.load(path)

    val_probs = data["val_probs"]
    val_labels = data["val_labels"]
    test_probs = data["test_probs"]
    test_labels = data["test_labels"]

    for alpha in alphas:
        print("\n====================================")
        print(f"MODEL: {model_name} | alpha={alpha}")
        print("====================================")

        result = run_class_conditional_conformal(
            cal_probs=val_probs,
            cal_labels=val_labels,
            test_probs=test_probs,
            test_labels=test_labels,
            alpha=alpha,
        )

        metrics = result["metrics"]

        # GLOBAL
        print(f"\nGlobal Coverage: {metrics['coverage']*100:.2f}%")
        print(f"Mean Set Size: {metrics['avg_set_size']:.2f}")
        print(f"Singleton Rate: {metrics['singleton_rate']:.2f}")

        # PER CLASS
        print("\n--- Per-Class Coverage ---")
        for c, cov in metrics["class_wise_coverage"].items():
            class_name = TISSUEMNIST_CLASSES[c]
            print(f"{class_name}: {cov * 100:.2f}%")

        results.append({
            "model": model_name,
            "alpha": alpha,
            "coverage": metrics["coverage"],
            "mean_set_size": metrics["avg_set_size"],
            "singleton_rate": metrics["singleton_rate"],
        })

print("\n=== CP COMPARISON ===\n")

for r in results:
    print(
        f"{r['model']} | alpha={r['alpha']} | "
        f"coverage={r['coverage']:.4f} | "
        f"set_size={r['mean_set_size']:.2f} | "
        f"singleton={r['singleton_rate']:.2f}"
    )
