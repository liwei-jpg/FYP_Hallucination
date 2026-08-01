# ============================================================================
# train_classifier.py
# ----------------------------------------------------------------------------
# WHAT THIS FILE DOES (in simple words):
# This script TRAINS the hallucination detector (the "brain" of the project).
#
# It reads the dataset of answers (features_2000.csv), where each answer already
# has 10 numeric features and a Label (0 = grounded/correct, 1 = hallucinated).
# It then:
#   1. Splits the data into a training set (to learn from) and a test set
#      (to check how well it learned).
#   2. Trains a Logistic Regression model - a simple, fast machine-learning
#      model that learns to tell hallucinated answers from grounded ones.
#   3. Measures how good it is (accuracy, confusion matrix, ROC-AUC, etc.).
#   4. Saves everything the report needs: a metrics summary, a classification
#      report, a confusion-matrix picture, and a feature-importance table.
#   5. Saves the trained model to classifier.pkl so the chatbot can load it.
# ============================================================================

# "os" lets us work with files and folders on the computer.
import os
# "pandas" (nickname "pd") reads spreadsheet/CSV data into a table we can use.
import pandas as pd
# "pickle" saves Python objects (like our trained model) to a file, and loads them back.
import pickle
# "numpy" (nickname "np") does fast maths on numbers.
import numpy as np
# "matplotlib" (nickname "plt") draws charts, used here for the confusion-matrix image.
import matplotlib.pyplot as plt
# Tool that splits data into training and testing portions.
from sklearn.model_selection import train_test_split
# The actual machine-learning model we train: Logistic Regression.
from sklearn.linear_model import LogisticRegression
# A set of tools to measure how well the model performs.
from sklearn.metrics import (
    confusion_matrix,        # a table of correct vs wrong predictions
    classification_report,   # precision/recall/F1 per class
    accuracy_score,          # overall percentage correct
    roc_auc_score,           # a score (0-1) for how well the model separates classes
    ConfusionMatrixDisplay   # helper that turns the confusion matrix into a picture
)

# =========================
# 1) Load dataset
# =========================
# Define file path constants to manage where things save cleanly.
# Where to read the training data from.
DATA_PATH = r"data\features_2000.csv"   # <-- your dataset file
# Where to save the trained model after training.
MODEL_OUT = r"data\classifier.pkl"      # <-- save trained classifier here

# Extra output files for report / analysis
# Where to write a short text summary of the results.
METRICS_OUT = r"data\metrics_summary.txt"
# Where to write the detailed precision/recall/F1 report.
REPORT_OUT = r"data\classification_report.txt"
# Where to write the ranked list of feature importance values.
FEATURE_IMPORTANCE_OUT = r"data\feature_importance.csv"
# Where to save the confusion-matrix picture.
CONFUSION_MATRIX_IMG = r"data\confusion_matrix.png"

# Read the CSV file into a table called "df" (short for "dataframe").
df = pd.read_csv(DATA_PATH)

# =========================
# 2) Choose features (X) and label (y)
# =========================
# Establish the complete list of 10 statistical parameters we extracted during inference.
# These are the 10 input columns the model will learn from.
feature_cols = [
    "mean_logprob", "min_logprob", "std_logprob",
    "mean_entropy", "max_entropy",
    "mean_margin", "min_margin",
    "frac_low_logprob", "length_tokens",
    "refusal"
]

# Remove any rows with missing values in features
# Clean dataset to drop corrupted or NA values that would break the matrix math.
# Delete any row that is missing one of the features or the Label, so the maths does not fail.
df = df.dropna(subset=feature_cols + ["Label"])

# "X" = the input features (the 10 columns the model reads).
X = df[feature_cols]
# "y" = the answer we want it to predict (0 = grounded, 1 = hallucinated).
y = df["Label"]

# Print how many rows of data we have.
print("Total rows:", len(df))
# Print how many grounded vs hallucinated examples there are.
print("Label counts:\n", y.value_counts())

# =========================
# 3) Train/test split
# =========================
# Split the data: 70% to train on, 30% to test on afterwards.
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.30,          # 70% train, 30% test
    random_state=42,         # fixed seed so the split is the same every run (reproducible)
    stratify=y               # keep label balance
)

# Print how many examples ended up in each set.
print("\nTrain size:", len(X_train))
print("Test size:", len(X_test))

# =========================
# 4) Train classifier
# =========================
# Create the Logistic Regression model (max_iter=3000 gives it enough steps to settle).
clf = LogisticRegression(max_iter=3000)
# Teach the model using the training data (this is the actual "learning" step).
clf.fit(X_train, y_train)

# =========================
# 5) Evaluate on test set
# =========================
# Ask the trained model to predict 0/1 labels for the unseen test answers.
y_pred = clf.predict(X_test)
# predict_proba gets continuous probabilities rather than flat 0/1, useful for AUC math.
# Also get the probability (0 to 1) that each test answer is hallucinated.
y_prob = clf.predict_proba(X_test)[:, 1]

# Collect key metrics using Sklearn tools.
# Work out the overall percentage the model got right.
acc = accuracy_score(y_test, y_pred)
# Build the confusion matrix (correct vs wrong counts for each class).
cm = confusion_matrix(y_test, y_pred)
# Build the detailed precision/recall/F1 report as text.
report = classification_report(y_test, y_pred)
# Work out the ROC-AUC score (how well the model separates the two classes).
auc = roc_auc_score(y_test, y_prob)

# Print the accuracy, first as a raw number then as a percentage.
print("\n=== Accuracy ===")
print(f"{acc:.6f}")
print(f"Accuracy: {acc * 100:.2f}%")

# Print the confusion matrix to the screen.
print("\n=== Confusion Matrix ===")
print(cm)

# Print the full classification report to the screen.
print("\n=== Classification Report ===")
print(report)

# Print the ROC-AUC score to the screen.
print("\n=== ROC-AUC ===")
print(f"{auc:.6f}")

# Save metrics summary for report use
# Write metrics into a clean text file to copy-paste into documentation.
# Open the summary file for writing ("w" means create/overwrite).
with open(METRICS_OUT, "w", encoding="utf-8") as f:
    # Write a title line.
    f.write("Testing Results\n")
    f.write("====================\n")
    # Write the dataset sizes.
    f.write(f"Total rows: {len(df)}\n")
    f.write(f"Train size: {len(X_train)}\n")
    f.write(f"Test size: {len(X_test)}\n\n")
    # Write the headline scores.
    f.write(f"Accuracy: {acc * 100:.2f}%\n")
    f.write(f"ROC-AUC: {auc:.6f}\n\n")
    # Write the confusion matrix.
    f.write("Confusion Matrix:\n")
    f.write(str(cm))
    f.write("\n")

# Save full classification report
# Open the report file and write the detailed precision/recall/F1 text into it.
with open(REPORT_OUT, "w", encoding="utf-8") as f:
    f.write(report)

# Save confusion matrix image
# Utilize matplot to render a visual block-grid image of true/false predictions.
# Prepare the confusion matrix as a drawable object.
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
# Create a blank chart of size 5x4 inches.
fig, ax = plt.subplots(figsize=(5, 4))
# Draw the confusion matrix onto the chart, in blue shades, showing whole-number counts, without a colour bar.
disp.plot(ax=ax, cmap="Blues", values_format="d", colorbar=False)
# Add a title.
plt.title("Confusion Matrix")
# Tidy the spacing.
plt.tight_layout()
# Save the confusion-matrix chart to an image file at high quality (300 dpi).
plt.savefig(CONFUSION_MATRIX_IMG, dpi=300, bbox_inches="tight")
# Close the chart to free memory.
plt.close(fig)

# Confirm on screen where each file was saved.
print(f"\n✅ Saved confusion matrix image to: {CONFUSION_MATRIX_IMG}")
print(f"✅ Saved metrics summary to: {METRICS_OUT}")
print(f"✅ Saved classification report to: {REPORT_OUT}")

# =========================
# 6) Feature validity (importance)
# Logistic regression coefficients show impact of each feature
# =========================
print("\n=== Feature Importance (Logistic Regression Coefficients) ===")
# Zip the feature strings with their corresponding mathematical weights determined by the model.
# Pair up each feature name with the weight (coefficient) the model learned for it.
pairs = list(zip(feature_cols, clf.coef_[0]))
# Sort them by magnitude (absolute value) so the strongest indicators show up first.
# Sort so the biggest-impact features (largest size, ignoring +/-) come first.
pairs_sorted = sorted(pairs, key=lambda x: abs(x[1]), reverse=True)

# An empty list we will fill with one row of information per feature.
feature_importance_rows = []

# Go through each feature and its weight, strongest first.
for name, coef in pairs_sorted:
    # A positive coefficient indicates higher values mean higher chance of hallucination.
    # Decide the plain-English direction: positive pushes towards hallucination, negative towards grounded.
    direction = "↑ hallucination" if coef > 0 else "↓ grounded"
    # Print the feature name, its weight, and its direction, neatly lined up.
    print(f"{name:18s} {coef: .4f}  ({direction})")
    # Store the same information as a row for saving to CSV.
    feature_importance_rows.append({
        "feature": name,
        "coefficient": coef,
        "abs_coefficient": abs(coef),
        "direction": direction
    })

# Save feature importance to CSV
# Turn the list of rows into a table.
fi_df = pd.DataFrame(feature_importance_rows)
# Save that table to a CSV file (without the extra index column).
fi_df.to_csv(FEATURE_IMPORTANCE_OUT, index=False, encoding="utf-8")

# Confirm where the feature-importance file was saved.
print(f"\n✅ Saved feature importance to: {FEATURE_IMPORTANCE_OUT}")

# =========================
# 7) Save model
# Save BOTH classifier and feature_cols (important!)
# =========================
# Open the model file for writing in binary mode ("wb").
with open(MODEL_OUT, "wb") as f:
    # We must save the feature_cols list alongside the model so the inference app knows exact input shapes.
    # Save the trained model AND the feature-name list together, so the chatbot feeds inputs in the right order.
    pickle.dump((clf, feature_cols), f)

# Confirm where the trained model was saved.
print(f"\n✅ Saved trained model to: {MODEL_OUT}")
