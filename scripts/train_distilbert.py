import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
from transformers import Trainer, TrainingArguments
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

# ---- 1) LOAD DATA ----
train_df = pd.read_csv("train_small.csv").sample(3000, random_state=42)  # Adjusted to 3000
val_df   = pd.read_csv("val_small.csv").sample(1000, random_state=42)  

# 🔹 Convert labels from 'real'/'fake' to 1/0
label_mapping = {"fake": 0, "real": 1}
train_df["label"] = train_df["label"].map(label_mapping)
val_df["label"]   = val_df["label"].map(label_mapping)

# DistilBERT tokenizer
tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")

# ---- 2) CUSTOM DATASET CLASS ----
class FakeNewsDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = int(self.labels[idx])  # Ensuring integer labels

        encoding = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt"
        )
        
        return {
            "input_ids": encoding["input_ids"].squeeze(),      
            "attention_mask": encoding["attention_mask"].squeeze(),
            "labels": torch.tensor(label, dtype=torch.long)
        }

# ---- 3) PREPARE DATASETS ----
train_texts = train_df["clean_text"].tolist()
train_labels = train_df["label"].tolist()
val_texts = val_df["clean_text"].tolist()
val_labels = val_df["label"].tolist()

train_dataset = FakeNewsDataset(train_texts, train_labels, tokenizer)
val_dataset   = FakeNewsDataset(val_texts, val_labels, tokenizer)

# ---- 4) LOAD DistilBERT MODEL ----
model = DistilBertForSequenceClassification.from_pretrained(
    "distilbert-base-uncased",
    num_labels=2
)

# ---- 5) TRAINING ARGUMENTS (Optimized for CPU) ----
training_args = TrainingArguments(
    output_dir="distilbert_outputs",
    num_train_epochs=3,              
    per_device_train_batch_size=2,   
    per_device_eval_batch_size=2,    
    evaluation_strategy="epoch",     
    save_strategy="epoch",           
    logging_dir="logs",
    logging_steps=50,
    learning_rate=1e-5,  
)

# ---- 6) METRICS FUNCTION ----
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    acc = accuracy_score(labels, preds)
    prec, rec, f1, _ = precision_recall_fscore_support(labels, preds, average="weighted")
    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1
    }

# ---- 7) TRAINER SETUP ----
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    compute_metrics=compute_metrics
)

# ---- 8) TRAIN ----
print("🚀 Training DistilBERT with 3000 train samples, 1000 val samples, 3 epochs...")
trainer.train()

# ---- 9) EVALUATE ----
print("🔍 Evaluating on validation set...")
eval_results = trainer.evaluate()
print(eval_results)

# ---- 10) SAVE MODEL ----
trainer.save_model("distilbert_model_small")
print("✅ Model saved to distilbert_model_small/")
