import pandas as pd
from scipy.sparse import load_npz
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib  # For saving the trained model

# ---------------------------
# 1) LOAD SPARSE TF-IDF DATA
# ---------------------------
train_tfidf = load_npz(r"C:\Users\Abdullah\Desktop\fakenewsproject\train\train_tfidf.npz")
val_tfidf = load_npz(r"C:\Users\Abdullah\Desktop\fakenewsproject\val\val_tfidf.npz")

# 2) LOAD LABELS (FROM PREPROCESSED CSV)
train_df = pd.read_csv(r"C:\Users\Abdullah\Desktop\fakenewsproject\train\train_cleaned.csv")
val_df   = pd.read_csv(r"C:\Users\Abdullah\Desktop\fakenewsproject\val\val_cleaned.csv")

train_labels = train_df["label"]
val_labels   = val_df["label"]

# ---------------------------
# 3) TRAIN LOGISTIC REGRESSION
# ---------------------------
logistic_model = LogisticRegression(max_iter=1000)  # Increase iterations so it converges
logistic_model.fit(train_tfidf, train_labels)

# ---------------------------
# 4) VALIDATE ON VAL DATA
# ---------------------------
val_preds = logistic_model.predict(val_tfidf)

val_accuracy = accuracy_score(val_labels, val_preds)
print("Validation Accuracy:", val_accuracy)

print("\nClassification Report:")
print(classification_report(val_labels, val_preds))

print("Confusion Matrix:")
print(confusion_matrix(val_labels, val_preds))

# ---------------------------
# 5) SAVE THE TRAINED MODEL
# ---------------------------
joblib.dump(logistic_model, r"C:\Users\Abdullah\Desktop\fakenewsproject\logistic_model.joblib")
print("\nModel saved to logistic_model.joblib")
