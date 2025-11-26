import pandas as pd
from scipy.sparse import load_npz
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

# ---------------------------
# 1) LOAD SPARSE TF-IDF DATA
# ---------------------------
train_tfidf = load_npz(r"C:\Users\Abdullah\Desktop\fakenewsproject\train\train_tfidf.npz")
val_tfidf   = load_npz(r"C:\Users\Abdullah\Desktop\fakenewsproject\val\val_tfidf.npz")

# 2) LOAD LABELS (FROM PREPROCESSED CSV)
train_df = pd.read_csv(r"C:\Users\Abdullah\Desktop\fakenewsproject\train\train_cleaned.csv")
val_df   = pd.read_csv(r"C:\Users\Abdullah\Desktop\fakenewsproject\val\val_cleaned.csv")

train_labels = train_df["label"]
val_labels   = val_df["label"]

# ---------------------------
# 3) TRAIN LINEAR SVM
# ---------------------------
# LinearSVC is efficient for large text data. 
# 'max_iter=1000' ensures it has enough iterations to converge.
svm_model = LinearSVC(max_iter=1000)

print("Training LinearSVC...")
svm_model.fit(train_tfidf, train_labels)
print("Training complete.")

# ---------------------------
# 4) VALIDATE ON VAL DATA
# ---------------------------
val_preds = svm_model.predict(val_tfidf)

val_accuracy = accuracy_score(val_labels, val_preds)
print("Validation Accuracy:", val_accuracy)

print("\nClassification Report:")
print(classification_report(val_labels, val_preds))

print("Confusion Matrix:")
print(confusion_matrix(val_labels, val_preds))

# ---------------------------
# 5) SAVE THE TRAINED MODEL
# ---------------------------
model_path = r"C:\Users\Abdullah\Desktop\fakenewsproject\svm_model.joblib"
joblib.dump(svm_model, model_path)
print(f"\nModel saved to {model_path}")
