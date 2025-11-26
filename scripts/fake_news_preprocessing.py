import pandas as pd
import re
import nltk
import numpy as np
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import save_npz

# Download required NLTK resources
nltk.download('stopwords')
nltk.download('punkt')
nltk.download('wordnet')

# Define file paths
train_path = r"C:\Users\Abdullah\Desktop\fakenewsproject\train\train.csv"
val_path = r"C:\Users\Abdullah\Desktop\fakenewsproject\val\val.csv"
test_path = r"C:\Users\Abdullah\Desktop\fakenewsproject\test\test.csv"

# Load datasets
train_df = pd.read_csv(train_path)
val_df = pd.read_csv(val_path)
test_df = pd.read_csv(test_path)

# Text Preprocessing Function
def preprocess_text(text):
    if pd.isnull(text):  # Handle missing values
        return ""
    # Remove special characters, numbers, etc.
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    # Lowercase
    text = text.lower().strip()
    # Tokenize
    words = word_tokenize(text)
    # Remove stopwords
    stop_words = set(stopwords.words('english'))
    words = [word for word in words if word not in stop_words]
    # Lemmatize
    lemmatizer = WordNetLemmatizer()
    words = [lemmatizer.lemmatize(word) for word in words]
    return " ".join(words)

# Apply preprocessing to datasets
train_df["clean_text"] = train_df["text"].apply(preprocess_text)
val_df["clean_text"] = val_df["text"].apply(preprocess_text)
test_df["clean_text"] = test_df["text"].apply(preprocess_text)

# Display preprocessed data
print("Preprocessed Train Data:")
print(train_df.head())

# (Optional) Save the cleaned datasets
train_df.to_csv(r"C:\Users\Abdullah\Desktop\fakenewsproject\train\train_cleaned.csv", index=False)
val_df.to_csv(r"C:\Users\Abdullah\Desktop\fakenewsproject\val\val_cleaned.csv", index=False)
test_df.to_csv(r"C:\Users\Abdullah\Desktop\fakenewsproject\test\test_cleaned.csv", index=False)

# ------------- TF-IDF Feature Extraction (Sparse) -------------

# Initialize TF-IDF Vectorizer (reduce max_features if still too large)
tfidf_vectorizer = TfidfVectorizer(max_features=5000)

# Fit on training set & transform all sets
train_tfidf = tfidf_vectorizer.fit_transform(train_df["clean_text"])
val_tfidf = tfidf_vectorizer.transform(val_df["clean_text"])
test_tfidf = tfidf_vectorizer.transform(test_df["clean_text"])

# Save TF-IDF features as sparse matrices to avoid MemoryError
save_npz(r"C:\Users\Abdullah\Desktop\fakenewsproject\train\train_tfidf.npz", train_tfidf)
save_npz(r"C:\Users\Abdullah\Desktop\fakenewsproject\val\val_tfidf.npz", val_tfidf)
save_npz(r"C:\Users\Abdullah\Desktop\fakenewsproject\test\test_tfidf.npz", test_tfidf)

# Also save labels separately for train & val
train_df[["label"]].to_csv(r"C:\Users\Abdullah\Desktop\fakenewsproject\train\train_labels.csv", index=False)
val_df[["label"]].to_csv(r"C:\Users\Abdullah\Desktop\fakenewsproject\val\val_labels.csv", index=False)

print("\nSparse TF-IDF matrices saved successfully!")
print("Train shape:", train_tfidf.shape)
print("Val shape:  ", val_tfidf.shape)
print("Test shape: ", test_tfidf.shape)
