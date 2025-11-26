import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# Load predictions from CSV
df = pd.read_csv("val_predictions.csv")

# Check format of predicted labels
print("Unique predicted labels BEFORE mapping:", df["predicted_label"].unique())

# Map numeric labels to strings
label_map = {0: "fake", 1: "real"}
df["predicted_label"] = df["predicted_label"].map(label_map)

print("Unique predicted labels AFTER mapping:", df["predicted_label"].unique())

# Standardize labels (both true and predicted)
y_true = df["label"].astype(str).str.strip().str.lower()
y_pred = df["predicted_label"].astype(str).str.strip().str.lower()

# Compute evaluation metrics
accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred, pos_label="real")
recall = recall_score(y_true, y_pred, pos_label="real")
f1 = f1_score(y_true, y_pred, pos_label="real")

print("\n📊 Evaluation Metrics:")
print(f"✅ Accuracy : {accuracy:.4f}")
print(f"✅ Precision: {precision:.4f}")
print(f"✅ Recall   : {recall:.4f}")
print(f"✅ F1 Score : {f1:.4f}")

# Generate and save confusion matrix
cm = confusion_matrix(y_true, y_pred, labels=["real", "fake"])
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Real", "Fake"])
disp.plot(cmap=plt.cm.Blues)
plt.title("Confusion Matrix - Fake News Classifier")
plt.tight_layout()
plt.savefig("confusion_matrix.png")  # Saves image in working directory
plt.show()
