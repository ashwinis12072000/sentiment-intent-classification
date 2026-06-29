# Amazon Sentiment & Intent Analysis Pipeline
### Fine-tuned DistilBERT · 92% Sentiment Accuracy · 76% Intent Accuracy

End-to-end NLP pipeline that classifies Amazon product reviews by sentiment (positive, neutral, negative) and purchase intent using fine-tuned DistilBERT, with a zero-shot baseline comparison and Power BI dashboard exports.

## Results
| Task | Model | Accuracy | Macro F1 |
|------|-------|----------|----------|
| Sentiment | Fine-tuned DistilBERT | 92% | 0.91 |
| Intent | Fine-tuned DistilBERT | 76% | 0.42 |
| Sentiment (baseline) | Zero-shot NLI | 42% | 0.40 |

Fine-tuning improved sentiment accuracy by **50 percentage points** over zero-shot baseline.

## Pipeline Architecture
Raw Reviews → Preprocessing → Zero-shot Baseline → Fine-tune DistilBERT → Evaluate → Power BI Export → Streamlit Demo

## Project Structure 
amazon-sentiment-intent-analysis/

├── data_prep.py           # Load and save Amazon reviews dataset

├── preprocess.py          # Label engineering, intent assignment

├── baseline.py            # Zero-shot classification with NLI model

├── train.py               # Fine-tune DistilBERT for sentiment + intent

├── evaluate.py            # Metrics, classification report

├── export_for_powerbi.py  # CSV exports for Power BI dashboard

├── app.py                 # Streamlit demo

└── requirements.txt

## Setup
```bash
pip install -r requirements.txt
python data_prep.py          # Download dataset
python preprocess.py         # Engineer labels
python baseline.py           # Run zero-shot baseline
python train.py              # Fine-tune models (~45 mins CPU)
python evaluate.py           # Evaluate and export predictions
streamlit run app.py         # Launch demo
```

## Key Technical Decisions
- **Zero-shot baseline first**: Established 42% accuracy floor before fine-tuning to quantify improvement
- **Separate models for sentiment and intent**: Allows independent optimization per task
- **Dynamic padding**: DataCollatorWithPadding handles variable-length sequences efficiently
- **Label engineering**: Rule-based intent labeling from keyword patterns, enabling supervised learning without manual annotation

## Model Limitations
- Intent model struggles with minority classes (inquiry, return) due to class imbalance
- Question-style text occasionally misclassified as negative due to training data bias
- Would improve with SMOTE oversampling or class-weighted loss for minority intents

## Power BI Dashboard
Six CSV exports generated for dashboard:
- Sentiment distribution summary
- Intent distribution summary  
- Sentiment vs intent cross analysis
- Negative review keyword clusters
- Review volume by product category
- Full predictions dataset
