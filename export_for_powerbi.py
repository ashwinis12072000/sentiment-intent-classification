import pandas as pd
from collections import Counter
import re

# Load predictions
df = pd.read_csv("data/predictions.csv")

# 1. Sentiment summary
sentiment_summary = df.groupby("sentiment_pred").size().reset_index(name="count")
sentiment_summary.to_csv("data/powerbi_sentiment_summary.csv", index=False)

# 2. Intent summary
intent_summary = df.groupby("intent_pred").size().reset_index(name="count")
intent_summary.to_csv("data/powerbi_intent_summary.csv", index=False)

# 3. Sentiment vs Intent cross table
cross_table = df.groupby(["sentiment_pred", "intent_pred"]).size().reset_index(name="count")
cross_table.to_csv("data/powerbi_sentiment_intent_cross.csv", index=False)

# 4. Keyword extraction for complaint clusters
def extract_keywords(texts, top_n=20):
    stopwords = {"the", "a", "an", "is", "it", "this", "and", "or", "but",
                 "i", "my", "me", "we", "was", "are", "be", "to", "of",
                 "in", "for", "on", "with", "as", "at", "by", "from"}
    words = []
    for text in texts:
        tokens = re.findall(r'\b[a-z]{3,}\b', str(text).lower())
        words.extend([w for w in tokens if w not in stopwords])
    return Counter(words).most_common(top_n)

# Keywords from negative reviews
negative_texts = df[df["sentiment_pred"] == "negative"]["text"]
neg_keywords = extract_keywords(negative_texts)
neg_kw_df = pd.DataFrame(neg_keywords, columns=["keyword", "frequency"])
neg_kw_df.to_csv("data/powerbi_negative_keywords.csv", index=False)

# 5. Review volume — simulate product categories
import random
random.seed(42)
categories = ["Electronics", "Books", "Clothing", "Home", "Beauty"]
df["category"] = [random.choice(categories) for _ in range(len(df))]
volume = df.groupby(["category", "sentiment_pred"]).size().reset_index(name="count")
volume.to_csv("data/powerbi_volume_by_category.csv", index=False)

# 6. Full predictions export
df.to_csv("data/powerbi_full_data.csv", index=False)

print("Power BI exports saved:")
print("- powerbi_sentiment_summary.csv")
print("- powerbi_intent_summary.csv")
print("- powerbi_sentiment_intent_cross.csv")
print("- powerbi_negative_keywords.csv")
print("- powerbi_volume_by_category.csv")
print("- powerbi_full_data.csv")