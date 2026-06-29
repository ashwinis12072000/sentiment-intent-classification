import streamlit as st
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
import torch
import torch.nn.functional as F
import pickle

# Labels and styling
SENTIMENT_EMOJIS = {"negative": "😠", "neutral": "😐", "positive": "😊"}
INTENT_EMOJIS = {"purchase_intent": "🛒", "return_intent": "↩️", 
                 "inquiry_intent": "❓", "no_clear_intent": "💭"}
SENTIMENT_COLORS = {"negative": "#D0021B", "neutral": "#F5A623", "positive": "#27AE60"}

@st.cache_resource
def load_models():
    tokenizer = DistilBertTokenizer.from_pretrained("./models/sentiment_model")
    
    sentiment_model = DistilBertForSequenceClassification.from_pretrained("./models/sentiment_model")
    sentiment_model.eval()
    
    intent_model = DistilBertForSequenceClassification.from_pretrained("./models/intent_model")
    intent_model.eval()
    
    with open("./models/sentiment_encoder.pkl", "rb") as f:
        sentiment_le = pickle.load(f)
    with open("./models/intent_encoder.pkl", "rb") as f:
        intent_le = pickle.load(f)
    
    return tokenizer, sentiment_model, intent_model, sentiment_le, intent_le

def predict(text, tokenizer, model, le):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
    with torch.no_grad():
        outputs = model(**inputs)
    probs = F.softmax(outputs.logits, dim=1).squeeze().tolist()
    pred_idx = probs.index(max(probs))
    return le.classes_[pred_idx], dict(zip(le.classes_, probs))

# UI
st.set_page_config(page_title="Amazon Review Analyzer", page_icon="🛍️", layout="centered")
st.title("🛍️ Amazon Review Sentiment & Intent Analyzer")
st.caption("Fine-tuned DistilBERT · 92% Sentiment Accuracy · 76% Intent Accuracy")

tokenizer, sentiment_model, intent_model, sentiment_le, intent_le = load_models()

text = st.text_area("Enter a product review:", 
                    placeholder="e.g. This product broke after one day, total waste of money!",
                    height=120)

if st.button("Analyze Review", type="primary"):
    if text.strip():
        with st.spinner("Analyzing..."):
            sentiment, sent_probs = predict(text, tokenizer, sentiment_model, sentiment_le)
            intent, intent_probs = predict(text, tokenizer, intent_model, intent_le)

        col1, col2 = st.columns(2)

        with col1:
            color = SENTIMENT_COLORS[sentiment]
            st.markdown(f"""
            <div style='background:{color}20; border-left:4px solid {color}; 
                        padding:16px; border-radius:8px'>
                <h3 style='margin:0; color:{color}'>
                    {SENTIMENT_EMOJIS[sentiment]} {sentiment.upper()}
                </h3>
                <p style='margin:4px 0 0; color:#666'>Sentiment</p>
            </div>""", unsafe_allow_html=True)

        with col2:
            st.markdown(f"""
            <div style='background:#7F77DD20; border-left:4px solid #7F77DD; 
                        padding:16px; border-radius:8px'>
                <h3 style='margin:0; color:#7F77DD'>
                    {INTENT_EMOJIS[intent]} {intent.replace("_", " ").upper()}
                </h3>
                <p style='margin:4px 0 0; color:#666'>Intent</p>
            </div>""", unsafe_allow_html=True)

        st.markdown("---")
        col3, col4 = st.columns(2)

        with col3:
            st.markdown("**Sentiment confidence:**")
            for label, prob in sorted(sent_probs.items(), key=lambda x: x[1], reverse=True):
                st.progress(prob, text=f"{SENTIMENT_EMOJIS[label]} {label}: {prob:.1%}")

        with col4:
            st.markdown("**Intent confidence:**")
            for label, prob in sorted(intent_probs.items(), key=lambda x: x[1], reverse=True):
                st.progress(prob, text=f"{INTENT_EMOJIS[label]} {label.replace('_',' ')}: {prob:.1%}")
    else:
        st.warning("Please enter a review first.")

st.markdown("---")
st.caption("Built with HuggingFace Transformers · DistilBERT · Streamlit")