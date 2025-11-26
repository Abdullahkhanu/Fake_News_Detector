import os
import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import (
    DistilBertTokenizerFast, 
    DistilBertForSequenceClassification, 
    Trainer, 
    TrainingArguments,
    EarlyStoppingCallback
)
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

# Use CPU only
device = torch.device("cpu")
print(f"Using device: {device}")

# ---------- 1. Load & Clean Data ----------
def load_data(path):
    df = pd.read_csv(path, sep="\t", header=None)
    df = df[[2, 1]]  # Column 2 = text, Column 1 = label
    df.columns = ["text", "label"]
    
    label_map = {
        "true": 0,
        "mostly-true": 1,
        "half-true": 2,
        "barely-true": 3,
        "false": 4,
        "pants-fire": 5
    }
    df["label"] = df["label"].map(label_map)
    df.dropna(inplace=True)
    return df

train_df = load_data(r"C:\Users\Abdullah\Desktop\fakenews\LIAR\train.tsv")
valid_df = load_data(r"C:\Users\Abdullah\Desktop\fakenews\LIAR\valid.tsv")

tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")

# ---------- 2. Dataset ----------
class FakeNewsDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.texts[idx],
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt"
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(),
            "attention_mask": encoding["attention_mask"].squeeze(),
            "labels": torch.tensor(self.labels[idx], dtype=torch.long)
        }

train_dataset = FakeNewsDataset(train_df["text"].tolist(), train_df["label"].tolist(), tokenizer)
val_dataset = FakeNewsDataset(valid_df["text"].tolist(), valid_df["label"].tolist(), tokenizer)

# ---------- 3. Model ----------
model = DistilBertForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=6)
model.to(device)

# ---------- 4. Training Args ----------
training_args = TrainingArguments(
    output_dir="distilbert_liar_outputs",
    num_train_epochs=5,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    evaluation_strategy="steps",
    save_strategy="steps",
    eval_steps=1000,
    save_steps=1000,
    save_total_limit=2,
    logging_dir="logs",
    logging_steps=100,
    learning_rate=1e-5,
    load_best_model_at_end=True,
    metric_for_best_model="f1",
)

# ---------- 5. Metrics ----------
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

# ---------- 6. Trainer Setup ----------
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    compute_metrics=compute_metrics,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=3)]
)

# ---------- 7. Resume from Checkpoint ----------
checkpoints_dir = "distilbert_liar_outputs"
last_checkpoint = None

if os.path.exists(checkpoints_dir):
    checkpoints = [f for f in os.listdir(checkpoints_dir) if f.startswith("checkpoint")]
    if checkpoints:
        last_checkpoint = os.path.join(checkpoints_dir, sorted(checkpoints, key=lambda x: int(x.split("-")[-1]))[-1])

if last_checkpoint:
    print(f"🔄 Resuming from {last_checkpoint}...")
    trainer.train(resume_from_checkpoint=last_checkpoint)
else:
    print("🚀 Starting training from scratch...")
    trainer.train()

# ---------- 8. Evaluate ----------
print("🔍 Evaluating...")
eval_results = trainer.evaluate()
print(eval_results)

# ---------- 9. Save ----------
trainer.save_model("distilbert_liar_model")
print("✅ Model saved to distilbert_liar_model/")
