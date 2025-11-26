import torch
import pandas as pd
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification

# Load trained model and tokenizer
model_path = "distilbert_model_small"
model = DistilBertForSequenceClassification.from_pretrained(model_path)
tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")

# Load test dataset
test_df = pd.read_csv("test/test_cleaned.csv").sample(1000, random_state=42)  # Take 1000 random samples

# Tokenize test data
test_texts = test_df["clean_text"].tolist()
encodings = tokenizer(test_texts, truncation=True, padding=True, max_length=128, return_tensors="pt")

# Move model to CPU
device = torch.device("cpu")
model.to(device)

# Run predictions
model.eval()
with torch.no_grad():
    outputs = model(input_ids=encodings["input_ids"], attention_mask=encodings["attention_mask"])
    predictions = torch.argmax(outputs.logits, dim=1).tolist()

# Convert predictions to labels
test_df["predicted_label"] = ["fake" if p == 0 else "real" for p in predictions]

# Save the results
test_df.to_csv("test_predictions.csv", index=False)
print("📁 Predictions saved to test_predictions.csv")
