import os
import pandas as pd
import pickle
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    roc_auc_score,
    ConfusionMatrixDisplay
)

# =========================
# 1) Load dataset
# =========================
# Define file path constants to manage where things save cleanly.
DATA_PATH = r"data\features_2000.csv"   # <-- your dataset file
MODEL_OUT = r"data\classifier.pkl"      # <-- save trained classifier here

# Extra output files for report / analysis
METRICS_OUT = r"data\metrics_summary.txt"
REPORT_OUT = r"data\classification_report.txt"
FEATURE_IMPORTANCE_OUT = r"data\feature_importance.csv"
CONFUSION_MATRIX_IMG = r"data\confusion_matrix.png"

df = pd.read_csv(DATA_PATH)

# =========================
# 2) Choose features (X) and label (y)
# =========================
# Establish the complete list of 10 statistical parameters we extracted during inference.
feature_cols = [
    "mean_logprob", "min_logprob", "std_logprob",
    "mean_entropy", "max_entropy",
    "mean_margin", "min_margin",
    "frac_low_logprob", "length_tokens",
    "refusal"
]

# Remove any rows with missing values in features
# Clean dataset to drop corrupted or NA values that would break the matrix math.
df = df.dropna(subset=feature_cols + ["Label"])

X = df[feature_cols]
y = df["Label"]

print("Total rows:", len(df))
print("Label counts:\n", y.value_counts())

# =========================
# 3) Train/test split
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.30,          # 70% train, 30% test
    random_state=42,
    stratify=y               # keep label balance
)

print("\nTrain size:", len(X_train))
print("Test size:", len(X_test))

# =========================
# 4) Train classifier
# =========================
clf = LogisticRegression(max_iter=3000)
clf.fit(X_train, y_train)

# =========================
# 5) Evaluate on test set
# =========================
y_pred = clf.predict(X_test)
# predict_proba gets continuous probabilities rather than flat 0/1, useful for AUC math.
y_prob = clf.predict_proba(X_test)[:, 1]

# Collect key metrics using Sklearn tools.
acc = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)
report = classification_report(y_test, y_pred)
auc = roc_auc_score(y_test, y_prob)

print("\n=== Accuracy ===")
print(f"{acc:.6f}")
print(f"Accuracy: {acc * 100:.2f}%")

print("\n=== Confusion Matrix ===")
print(cm)

print("\n=== Classification Report ===")
print(report)

print("\n=== ROC-AUC ===")
print(f"{auc:.6f}")

# Save metrics summary for report use
# Write metrics into a clean text file to copy-paste into documentation.
with open(METRICS_OUT, "w", encoding="utf-8") as f:
    f.write("Testing Results\n")
    f.write("====================\n")
    f.write(f"Total rows: {len(df)}\n")
    f.write(f"Train size: {len(X_train)}\n")
    f.write(f"Test size: {len(X_test)}\n\n")
    f.write(f"Accuracy: {acc * 100:.2f}%\n")
    f.write(f"ROC-AUC: {auc:.6f}\n\n")
    f.write("Confusion Matrix:\n")
    f.write(str(cm))
    f.write("\n")

# Save full classification report
with open(REPORT_OUT, "w", encoding="utf-8") as f:
    f.write(report)

# Save confusion matrix image
# Utilize matplot to render a visual block-grid image of true/false predictions.
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
fig, ax = plt.subplots(figsize=(5, 4))
disp.plot(ax=ax, cmap="Blues", values_format="d", colorbar=False)
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig(CONFUSION_MATRIX_IMG, dpi=300, bbox_inches="tight")
plt.close(fig)

print(f"\n✅ Saved confusion matrix image to: {CONFUSION_MATRIX_IMG}")
print(f"✅ Saved metrics summary to: {METRICS_OUT}")
print(f"✅ Saved classification report to: {REPORT_OUT}")

# =========================
# 6) Feature validity (importance)
# Logistic regression coefficients show impact of each feature
# =========================
print("\n=== Feature Importance (Logistic Regression Coefficients) ===")
# Zip the feature strings with their corresponding mathematical weights determined by the model.
pairs = list(zip(feature_cols, clf.coef_[0]))
# Sort them by magnitude (absolute value) so the strongest indicators show up first.
pairs_sorted = sorted(pairs, key=lambda x: abs(x[1]), reverse=True)

feature_importance_rows = []

for name, coef in pairs_sorted:
    # A positive coefficient indicates higher values mean higher chance of hallucination.
    direction = "↑ hallucination" if coef > 0 else "↓ grounded"
    print(f"{name:18s} {coef: .4f}  ({direction})")
    feature_importance_rows.append({
        "feature": name,
        "coefficient": coef,
        "abs_coefficient": abs(coef),
        "direction": direction
    })

# Save feature importance to CSV
fi_df = pd.DataFrame(feature_importance_rows)
fi_df.to_csv(FEATURE_IMPORTANCE_OUT, index=False, encoding="utf-8")

print(f"\n✅ Saved feature importance to: {FEATURE_IMPORTANCE_OUT}")

# =========================
# 7) Save model
# Save BOTH classifier and feature_cols (important!)
# =========================
with open(MODEL_OUT, "wb") as f:
    # We must save the feature_cols list alongside the model so the inference app knows exact input shapes.
    pickle.dump((clf, feature_cols), f)

print(f"\n✅ Saved trained model to: {MODEL_OUT}")