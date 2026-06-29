from transformers import pipeline
import pandas as pd
from sklearn.metrics import classification_report

print("Loading processed data...")
df = pd.read_csv("data/processed_reviews.csv").sample(200, random_state=42)

print("Loading zero-shot classifier...")
classifier = pipeline("zero-shot-classification", model="cross-encoder/nli-MiniLM2-L6-H768")
# Sentiment zero-shot
sentiment_labels = ["positive", "negative", "neutral"]
intent_labels = ["purchase intent", "return intent", "inquiry intent", "no clear intent"]

print("Running zero-shot sentiment classification (200 samples)...")
sentiment_preds = []
for text in df["text"]:
    result = classifier(text[:512], candidate_labels=sentiment_labels)
    sentiment_preds.append(result["labels"][0])

df["sentiment_pred"] = sentiment_preds

print("\nSentiment Zero-Shot Results:")
print(classification_report(df["sentiment"], df["sentiment_pred"]))

print("Running zero-shot intent classification (200 samples)...")
intent_preds = []
intent_map = {
    "purchase intent": "purchase_intent",
    "return intent": "return_intent", 
    "inquiry intent": "inquiry_intent",
    "no clear intent": "no_clear_intent"
}

for text in df["text"]:
    result = classifier(text[:512], candidate_labels=intent_labels)
    intent_preds.append(intent_map[result["labels"][0]])

df["intent_pred"] = intent_preds

print("\nIntent Zero-Shot Results:")
print(classification_report(df["intent"], df["intent_pred"], zero_division=0))

df.to_csv("data/baseline_results.csv", index=False)
print("Saved to data/baseline_results.csv")