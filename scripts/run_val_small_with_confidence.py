import torch
import pandas as pd
import torch.nn.functional as F
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification

# Load trained model
model_path = "distilbert_model_small"
model = DistilBertForSequenceClassification.from_pretrained(model_path)
tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")
model.eval()

# Load val_small.csv
df = pd.read_csv("val_small.csv")
texts = df["clean_text"].tolist()

# Tokenize
encodings = tokenizer(texts, truncation=True, padding=True, max_length=128, return_tensors="pt")

# Run predictions with confidence scores
with torch.no_grad():
    outputs = model(input_ids=encodings["input_ids"], attention_mask=encodings["attention_mask"])
    probs = F.softmax(outputs.logits, dim=1)
    confidences, predicted_classes = torch.max(probs, dim=1)

# Add predictions and confidence to DataFrame
df["predicted_label"] = predicted_classes.numpy()
df["confidence"] = confidences.numpy()
df["predicted_label"] = df["predicted_label"].apply(lambda x: "real" if x == 1 else "fake")

# Save to new file
df.to_csv("val_predictions_with_confidence.csv", index=False)
print("✅ Saved predictions with confidence to val_predictions_with_confidence.csv")
