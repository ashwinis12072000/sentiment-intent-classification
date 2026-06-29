import pandas as pd
import re

df = pd.read_csv("data/raw_reviews.csv")

# Map sentiment labels
df["sentiment"] = df["label"].map({0: "negative", 1: "positive"})

# Add neutral sentiment for mid-length ambiguous reviews
def assign_sentiment(row):
    text = str(row["content"]).lower()
    if row["label"] == 1 and any(w in text for w in ["okay", "ok", "average", "decent", "fine", "alright"]):
        return "neutral"
    if row["label"] == 0 and any(w in text for w in ["okay", "ok", "average", "decent", "fine", "alright"]):
        return "neutral"
    return row["sentiment"]

df["sentiment"] = df.apply(assign_sentiment, axis=1)

# Assign intent labels based on keywords
def assign_intent(text):
    text = str(text).lower()
    if any(w in text for w in ["buy", "purchase", "bought", "ordered", "recommend", "worth"]):
        return "purchase_intent"
    elif any(w in text for w in ["return", "refund", "broken", "defective", "damaged", "waste"]):
        return "return_intent"
    elif any(w in text for w in ["question", "wonder", "how", "does it", "will it", "can it"]):
        return "inquiry_intent"
    else:
        return "no_clear_intent"

df["intent"] = df["content"].apply(assign_intent)

# Combine title and content
df["text"] = df["title"].fillna("") + " " + df["content"].fillna("")
df["text"] = df["text"].apply(lambda x: re.sub(r'\s+', ' ', x).strip())

# Keep relevant columns
df = df[["text", "sentiment", "intent"]]

print(df["sentiment"].value_counts())
print(df["intent"].value_counts())
print(df.head())

df.to_csv("data/processed_reviews.csv", index=False)
print("Saved to data/processed_reviews.csv")