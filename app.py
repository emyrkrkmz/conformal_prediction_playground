import os
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

from cp import run_split_conformal, run_class_conditional_conformal

OUTPUT_DIR = "./outputs"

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

MODELS = {
    "ResNet18 - 28": "resnet18_28_tissuemnist_scratch",
    "ResNet18 - 224": "resnet18_224_tissuemnist_scratch",
    "ResNet50 - 28": "resnet50_28_tissuemnist",
    "ResNet50 - 224": "resnet50_224_tissuemnist",
    "DenseNet": "densenet_tissuemnist",
    "ViT Model 2": "vit_model2_tissuemnist",
    "ViT Model 1": "vit_model1_tissuemnist",

    # "AutoKeras": "autokeras_tissuemnist",
}

st.set_page_config(page_title="Conformal Prediction Playground", layout="wide")

st.title("Conformal Prediction Playground")
st.write("Interactive uncertainty analysis on TissueMNIST classification models.")

# Sidebar
st.sidebar.header("Controls")

model_display = st.sidebar.selectbox("Model", list(MODELS.keys()))
model_name = MODELS[model_display]

cp_method = st.sidebar.selectbox(
    "Conformal Method",
    ["Standard Split CP", "Class-Conditional CP"]
)

confidence = st.sidebar.slider(
    "Confidence Level",
    min_value=0.70,
    max_value=0.99,
    value=0.90,
    step=0.01,
)

alpha = 1 - confidence

class_filter = st.sidebar.selectbox(
    "Class Filter",
    ["All Classes"] + [f"{i}: {name}" for i, name in TISSUEMNIST_CLASSES.items()]
)

# Load data
path = os.path.join(OUTPUT_DIR, f"{model_name}_outputs.npz")

if not os.path.exists(path):
    st.error(f"Output file not found: {path}")
    st.stop()

data = np.load(path)

val_probs = data["val_probs"]
val_labels = data["val_labels"].reshape(-1)
test_probs = data["test_probs"]
test_labels = data["test_labels"].reshape(-1)

# Run CP
if cp_method == "Standard Split CP":
    result = run_split_conformal(
        cal_probs=val_probs,
        cal_labels=val_labels,
        test_probs=test_probs,
        test_labels=test_labels,
        alpha=alpha,
    )
else:
    result = run_class_conditional_conformal(
        cal_probs=val_probs,
        cal_labels=val_labels,
        test_probs=test_probs,
        test_labels=test_labels,
        alpha=alpha,
    )

metrics = result["metrics"]
pred_sets = result["pred_sets"]

set_sizes = pred_sets.sum(axis=1)
covered = pred_sets[np.arange(len(test_labels)), test_labels]

# Top metrics
col1, col2, col3, col4 = st.columns(4)

col1.metric("Target Coverage", f"{confidence*100:.0f}%")
col2.metric("Empirical Coverage", f"{metrics['coverage']*100:.2f}%")
col3.metric("Mean Set Size", f"{metrics['avg_set_size']:.2f}")
col4.metric("Singleton Rate", f"{metrics['singleton_rate']*100:.2f}%")

st.divider()

# Per-class coverage table
per_class_rows = []

for c, cov in metrics["class_wise_coverage"].items():
    idx = test_labels == c
    per_class_rows.append({
        "Class ID": c,
        "Class Name": TISSUEMNIST_CLASSES[c],
        "Coverage": cov,
        "Coverage (%)": cov * 100,
        "Mean Set Size": set_sizes[idx].mean(),
        "Samples": idx.sum(),
    })

df_class = pd.DataFrame(per_class_rows)

if class_filter != "All Classes":
    selected_class = int(class_filter.split(":")[0])
    df_class = df_class[df_class["Class ID"] == selected_class]

left, right = st.columns(2)

with left:
    st.subheader("Per-Class Coverage")
    fig_cov = px.bar(
        df_class,
        x="Class Name",
        y="Coverage (%)",
        text=df_class["Coverage (%)"].round(3),
        title="Coverage by Class",
    )
    fig_cov.update_layout(xaxis_tickangle=-35)
    st.plotly_chart(fig_cov, use_container_width=True)

with right:
    st.subheader("Per-Class Mean Set Size")
    fig_size = px.bar(
        df_class,
        x="Class Name",
        y="Mean Set Size",
        text=df_class["Mean Set Size"].round(3),
        title="Prediction Set Size by Class",
    )
    fig_size.update_layout(xaxis_tickangle=-35)
    st.plotly_chart(fig_size, use_container_width=True)

st.subheader("Per-Class Table")
st.dataframe(
    df_class[["Class ID", "Class Name", "Coverage (%)", "Mean Set Size", "Samples"]],
    use_container_width=True,
)

st.divider()

# Sample-level explorer
st.subheader("Sample-Level Explorer")

sample_type = st.selectbox(
    "Sample Type",
    [
        "Random",
        "Covered Samples",
        "Not Covered Samples",
        "Singleton Predictions",
        "Ambiguous Predictions",
    ],
)

indices = np.arange(len(test_labels))

if sample_type == "Covered Samples":
    indices = indices[covered]
elif sample_type == "Not Covered Samples":
    indices = indices[~covered]
elif sample_type == "Singleton Predictions":
    indices = indices[set_sizes == 1]
elif sample_type == "Ambiguous Predictions":
    indices = indices[set_sizes > 1]

if len(indices) == 0:
    st.warning("No samples found for this filter.")
else:
    selected_idx = st.slider(
        "Select Sample Index",
        min_value=0,
        max_value=len(indices) - 1,
        value=0,
    )

    real_idx = indices[selected_idx]

    probs = test_probs[real_idx]
    true_label = int(test_labels[real_idx])
    pred_label = int(np.argmax(probs))
    pred_set = np.where(pred_sets[real_idx])[0].tolist()

    c1, c2, c3 = st.columns(3)

    c1.metric("True Label", f"{true_label}: {TISSUEMNIST_CLASSES[true_label]}")
    c2.metric("Top-1 Prediction", f"{pred_label}: {TISSUEMNIST_CLASSES[pred_label]}")
    c3.metric("Prediction Set Size", len(pred_set))

    st.write("Prediction Set:")
    st.write([f"{c}: {TISSUEMNIST_CLASSES[c]}" for c in pred_set])

    prob_df = pd.DataFrame({
        "Class": [TISSUEMNIST_CLASSES[i] for i in range(len(probs))],
        "Probability": probs,
        "Included in CP Set": pred_sets[real_idx],
    })

    fig_probs = px.bar(
        prob_df,
        x="Class",
        y="Probability",
        color="Included in CP Set",
        title="Softmax Probabilities and CP Set",
    )
    fig_probs.update_layout(xaxis_tickangle=-35)
    st.plotly_chart(fig_probs, use_container_width=True)