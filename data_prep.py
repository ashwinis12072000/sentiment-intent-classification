from datasets import load_dataset
import pandas as pd
import os

print("Loading dataset...")
dataset = load_dataset("fancyzhx/amazon_polarity")

# Take 10,000 samples
df = pd.DataFrame(dataset["train"].select(range(10000)))
print(df.columns.tolist())
print(df.head())
print(f"Shape: {df.shape}")

os.makedirs("data", exist_ok=True)
df.to_csv("data/raw_reviews.csv", index=False)
print("Saved to data/raw_reviews.csv")