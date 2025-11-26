import torch
import pandas as pd
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification

# Load model and tokenizer
model_path = "distilbert_model_small"
model = DistilBertForSequenceClassification.from_pretrained(model_path)
tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")

# Load validation set (with labels)
val_df = pd.read_csv("val_small.csv")
texts = val_df["clean_text"].tolist()

# Tokenize
encodings = tokenizer(texts, truncation=True, padding=True, max_length=128, return_tensors="pt")

# Run predictions
device = torch.device("cpu")
model.to(device)
model.eval()
with torch.no_grad():
    outputs = model(input_ids=encodings["input_ids"], attention_mask=encodings["attention_mask"])
    predictions = torch.argmax(outputs.logits, dim=1).tolist()

# Save predictions
val_df["predicted_label"] = predictions
val_df.to_csv("val_predictions.csv", index=False)
print("✅ Predictions saved to val_predictions.csv")
