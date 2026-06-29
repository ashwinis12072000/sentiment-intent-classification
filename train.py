import torch
from datasets import Dataset
from transformers import (
    DistilBertTokenizer,
    DistilBertForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import pandas as pd
import numpy as np
import pickle
import os

# Load data
print("Loading data...")
df = pd.read_csv("data/processed_reviews.csv").dropna().sample(3000, random_state=42)

# ── Sentiment model ──────────────────────────────────────────
print("\n--- Training Sentiment Model ---")

le_sentiment = LabelEncoder()
df["sentiment_label"] = le_sentiment.fit_transform(df["sentiment"])

train_df, val_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df["sentiment_label"])

tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")

def tokenize(batch):
    return tokenizer(batch["text"], truncation=True, max_length=128)

train_ds = Dataset.from_pandas(train_df[["text", "sentiment_label"]].rename(columns={"sentiment_label": "labels"}))
val_ds   = Dataset.from_pandas(val_df[["text", "sentiment_label"]].rename(columns={"sentiment_label": "labels"}))

train_ds = train_ds.map(tokenize, batched=True)
val_ds   = val_ds.map(tokenize, batched=True)
train_ds.set_format("torch", columns=["input_ids", "attention_mask", "labels"])
val_ds.set_format("torch", columns=["input_ids", "attention_mask", "labels"])

collator = DataCollatorWithPadding(tokenizer=tokenizer)

sentiment_model = DistilBertForSequenceClassification.from_pretrained(
    "distilbert-base-uncased", num_labels=len(le_sentiment.classes_)
)

args = TrainingArguments(
    output_dir="./models/sentiment",
    num_train_epochs=2,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    logging_steps=100,
)

trainer = Trainer(
    model=sentiment_model,
    args=args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    data_collator=collator,
)

print("Training sentiment model...")
trainer.train()
trainer.save_model("./models/sentiment_model")
tokenizer.save_pretrained("./models/sentiment_model")

os.makedirs("models", exist_ok=True)
with open("models/sentiment_encoder.pkl", "wb") as f:
    pickle.dump(le_sentiment, f)

print("Sentiment model saved.")

# ── Intent model ─────────────────────────────────────────────
print("\n--- Training Intent Model ---")

le_intent = LabelEncoder()
df["intent_label"] = le_intent.fit_transform(df["intent"])

train_df2, val_df2 = train_test_split(df, test_size=0.2, random_state=42, stratify=df["intent_label"])

train_ds2 = Dataset.from_pandas(train_df2[["text", "intent_label"]].rename(columns={"intent_label": "labels"}))
val_ds2   = Dataset.from_pandas(val_df2[["text", "intent_label"]].rename(columns={"intent_label": "labels"}))

train_ds2 = train_ds2.map(tokenize, batched=True)
val_ds2   = val_ds2.map(tokenize, batched=True)
train_ds2.set_format("torch", columns=["input_ids", "attention_mask", "labels"])
val_ds2.set_format("torch", columns=["input_ids", "attention_mask", "labels"])

intent_model = DistilBertForSequenceClassification.from_pretrained(
    "distilbert-base-uncased", num_labels=len(le_intent.classes_)
)

args2 = TrainingArguments(
    output_dir="./models/intent",
    num_train_epochs=2,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    logging_steps=100,
)

trainer2 = Trainer(
    model=intent_model,
    args=args2,
    train_dataset=train_ds2,
    eval_dataset=val_ds2,
    data_collator=collator,
)

print("Training intent model...")
trainer2.train()
trainer2.save_model("./models/intent_model")

with open("models/intent_encoder.pkl", "wb") as f:
    pickle.dump(le_intent, f)

print("Intent model saved.")
print("\nAll models trained and saved!")