# ============================================================
# SkillCraft Technology Internship
# Task 2 : Customer Churn Prediction using Machine Learning
# ============================================================
# Description:
# This project predicts customer churn using a Random Forest
# Classifier on the Telco Customer Churn dataset.
#
# Technologies Used:
# - Python
# - Pandas
# - NumPy
# - Matplotlib
# - Seaborn
# - Scikit-learn
#
# Output:
# - Customer Churn Prediction
# - Classification Report
# - ROC AUC Score
# - Confusion Matrix Visualization
# - Feature Importance Analysis
# ============================================================


# ============================================================
# 1. IMPORT REQUIRED LIBRARIES
# ============================================================

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score
)
from sklearn.model_selection import train_test_split


# ============================================================
# 2. VISUALIZATION SETTINGS
# ============================================================

sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (8, 5)


# ============================================================
# 3. LOAD DATASET
# ============================================================

print("=" * 60)
print("STEP 1 : LOADING TELCO CHURN DATASET")
print("=" * 60)

# Load CSV dataset
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

# Display dataset shape
print(f"\nDataset Shape : {df.shape}")


# ============================================================
# 4. DATA CLEANING & PREPROCESSING
# ============================================================

print("\n" + "=" * 60)
print("STEP 2 : DATA CLEANING & PREPROCESSING")
print("=" * 60)

# ------------------------------------------------------------
# Remove customerID column
# It is unique and not useful for prediction
# ------------------------------------------------------------

df = df.drop(columns=["customerID"])

# ------------------------------------------------------------
# Convert TotalCharges to numeric datatype
# Invalid values become NaN
# ------------------------------------------------------------

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

# Count missing values
missing_charges = df["TotalCharges"].isnull().sum()

# Remove rows with missing TotalCharges
df = df.dropna(subset=["TotalCharges"])

print(
    f"\nDropped {missing_charges} rows "
    f"with missing TotalCharges."
)

# ------------------------------------------------------------
# Convert target column 'Churn' into binary values
# Yes -> 1
# No  -> 0
# ------------------------------------------------------------

df["Churn"] = df["Churn"].map({
    "Yes": 1,
    "No": 0
})

print("\nData Cleaning Completed Successfully.")


# ============================================================
# 5. FEATURE ENCODING
# ============================================================

print("\n" + "=" * 60)
print("STEP 3 : ENCODING CATEGORICAL FEATURES")
print("=" * 60)

# ------------------------------------------------------------
# Separate Features and Target Variable
# ------------------------------------------------------------

X = df.drop(columns=["Churn"])
y = df["Churn"]

# ------------------------------------------------------------
# Apply One-Hot Encoding
# Converts categorical columns into numerical values
# ------------------------------------------------------------

X_encoded = pd.get_dummies(
    X,
    drop_first=True
)

print(
    f"\nEncoded Feature Matrix Shape : "
    f"{X_encoded.shape}"
)


# ============================================================
# 6. TRAIN-TEST SPLIT
# ============================================================

print("\n" + "=" * 60)
print("STEP 4 : TRAIN-TEST SPLIT")
print("=" * 60)

# ------------------------------------------------------------
# Split dataset into:
# 80% Training Data
# 20% Testing Data
# stratify=y preserves class balance
# ------------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X_encoded,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print(
    f"\nTraining Samples : {X_train.shape[0]}"
)

print(
    f"Testing Samples  : {X_test.shape[0]}"
)


# ============================================================
# 7. MODEL TRAINING
# ============================================================

print("\n" + "=" * 60)
print("STEP 5 : TRAINING RANDOM FOREST MODEL")
print("=" * 60)

# ------------------------------------------------------------
# Initialize Random Forest Classifier
# ------------------------------------------------------------

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced"
)

# Train the model
model.fit(X_train, y_train)

print("\nModel Training Completed Successfully.")


# ============================================================
# 8. MODEL EVALUATION
# ============================================================

print("\n" + "=" * 60)
print("STEP 6 : MODEL EVALUATION")
print("=" * 60)

# ------------------------------------------------------------
# Predict customer churn
# ------------------------------------------------------------

y_pred = model.predict(X_test)

# Predict churn probabilities
y_probs = model.predict_proba(X_test)[:, 1]

# ------------------------------------------------------------
# Classification Report
# ------------------------------------------------------------

print("\nClassification Report:\n")

print(
    classification_report(
        y_test,
        y_pred
    )
)

# ------------------------------------------------------------
# ROC AUC Score
# ------------------------------------------------------------

roc_score = roc_auc_score(
    y_test,
    y_probs
)

print(f"ROC AUC Score : {roc_score:.4f}")


# ============================================================
# 9. DATA VISUALIZATION
# ============================================================

print("\n" + "=" * 60)
print("STEP 7 : GENERATING VISUALIZATIONS")
print("=" * 60)

# ------------------------------------------------------------
# Visualization 1 : Confusion Matrix
# ------------------------------------------------------------

plt.figure(figsize=(6, 4))

cm = confusion_matrix(y_test, y_pred)

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    cbar=False,
    xticklabels=["Retained", "Churned"],
    yticklabels=["Retained", "Churned"]
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")

plt.tight_layout()

# Window Name
plt.gcf().canvas.manager.set_window_title("Task 2")

plt.show()


# ------------------------------------------------------------
# Visualization 2 : Feature Importance
# ------------------------------------------------------------

plt.figure(figsize=(10, 5))

# Get feature importance scores
importances = model.feature_importances_

# Get top 10 important features
indices = np.argsort(importances)[::-1][:10]

sns.barplot(
    x=importances[indices],
    y=X_encoded.columns[indices],
    hue=X_encoded.columns[indices],
    palette="viridis",
    legend=False
)

plt.title(
    "Top 10 Most Important Features Driving Churn"
)

plt.xlabel("Feature Importance Score")
plt.ylabel("Features")

plt.tight_layout()

# Window Name
plt.gcf().canvas.manager.set_window_title("Task 2")

plt.show()


# ============================================================
# 10. PROJECT COMPLETION MESSAGE
# ============================================================

print("\n" + "=" * 60)
print("TASK 2 COMPLETED SUCCESSFULLY")
print("=" * 60)

print("\nCustomer Churn Prediction Model Executed Successfully.")
print("All Visualizations Generated Successfully.")

# ============================================================
# END OF PROJECT
# ============================================================