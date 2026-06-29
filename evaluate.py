from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
from sklearn.metrics import classification_report
import torch
import pandas as pd
import pickle

# Load data
df = pd.read_csv("data/processed_reviews.csv").dropna().sample(3000, random_state=42)
_, val_df = __import__('sklearn.model_selection', fromlist=['train_test_split']).train_test_split(
    df, test_size=0.2, random_state=42
)

tokenizer = DistilBertTokenizer.from_pretrained("./models/sentiment_model")

def predict(texts, model_path, encoder_path):
    model = DistilBertForSequenceClassification.from_pretrained(model_path)
    model.eval()
    with open(encoder_path, "rb") as f:
        le = pickle.load(f)
    preds = []
    for text in texts:
        inputs = tokenizer(str(text), return_tensors="pt", truncation=True, max_length=128)
        with torch.no_grad():
            outputs = model(**inputs)
        pred = torch.argmax(outputs.logits, dim=1).item()
        preds.append(le.classes_[pred])
    return preds

print("Evaluating sentiment model...")
texts = val_df["text"].tolist()
sentiment_preds = predict(texts, "./models/sentiment_model", "./models/sentiment_encoder.pkl")
print(classification_report(val_df["sentiment"].tolist(), sentiment_preds))

print("Evaluating intent model...")
intent_preds = predict(texts, "./models/intent_model", "./models/intent_encoder.pkl")
print(classification_report(val_df["intent"].tolist(), intent_preds))

# Save predictions for Power BI
val_df = val_df.copy()
val_df["sentiment_pred"] = sentiment_preds
val_df["intent_pred"] = intent_preds
val_df.to_csv("data/predictions.csv", index=False)
print("Saved predictions to data/predictions.csv")
